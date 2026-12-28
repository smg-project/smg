use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, Request, StatusCode},
};
use common::{
    mock_worker::{set_request_recorder, RequestRecorder},
    AppTestContext, TestRouterConfig, TestWorkerConfig,
};
use serde_json::json;
use tower::ServiceExt;

use crate::common;

#[tokio::test]
async fn a_structural_tag_response_format_reaches_the_worker_as_sent() {
    let recorder = RequestRecorder::new();
    set_request_recorder(19320, recorder.clone());
    let ctx = AppTestContext::new_with_config(
        TestRouterConfig::round_robin(0),
        vec![TestWorkerConfig::healthy(19320)],
    )
    .await;
    let app = ctx.create_app();

    let payload = json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "Report the weather for Berlin as <w>{json}</w>."}],
        "response_format": {
            "type": "structural_tag",
            "structures": [{
                "begin": "<w>",
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "temp_c": {"type": "integer"}},
                    "required": ["city", "temp_c"],
                    "additionalProperties": false
                },
                "end": "</w>"
            }],
            "triggers": ["<w>"]
        },
        "stream": false
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let body = recorder.only_body();
    assert_eq!(body["response_format"], payload["response_format"]);
    assert_eq!(
        body["response_format"].to_string(),
        payload["response_format"].to_string()
    );
    ctx.shutdown().await;
}
