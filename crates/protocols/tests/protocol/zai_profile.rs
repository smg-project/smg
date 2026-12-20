use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, responses::ResponsesRequest,
    validated::Normalizable,
};
use serde_json::json;
use validator::Validate;

#[expect(clippy::expect_used, reason = "test helper")]
fn request(effort: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3",
        "max_tokens": 8,
        "reasoning_effort": effort,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("request")
}

#[expect(clippy::expect_used, reason = "test helper")]
fn responses_request(model: &str, reasoning: Option<serde_json::Value>) -> ResponsesRequest {
    let mut body = json!({
        "model": model,
        "input": "hi",
    });
    if let Some(reasoning) = reasoning {
        body["reasoning"] = reasoning;
    }
    let mut req: ResponsesRequest = serde_json::from_value(body).expect("responses request");
    req.normalize();
    req
}

#[test]
fn a_glm53_request_with_the_default_medium_effort_is_served() {
    let mut req = request("medium");
    req.normalize();
    assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    assert!(req.validate().is_ok());

    let mut req = request("high");
    req.normalize();
    assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    assert!(req.validate().is_ok());

    // The series cannot switch thinking off. `minimal` means `low`, not "no thinking".
    let mut req = request("minimal");
    req.normalize();
    assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
    assert_eq!(req.template_thinking(), None);
    assert!(req.validate().is_ok());

    let mut req = request("none");
    req.normalize();
    assert_eq!(req.reasoning_effort.as_deref(), Some("none"));
    let error = req
        .validate()
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(error.contains("invalid reasoning_effort"), "{error}");
}

#[test]
fn a_glm53_responses_request_refuses_none_and_matches_chat_completions() {
    const OPAQUE_ALIAS: &str = "responses-opaque-alias-of-glm53";
    const KIMI_ALIAS: &str = "kimi-k2-responses-alias-of-glm53";
    const OPAQUE_CHECKPOINT: &str = "responses-opaque-checkpoint-under-glm53";
    const GLM_TO_DEEPSEEK: &str = "glm-5.3-responses-alias-of-deepseek";
    ProviderProfile::register_model_aliases([
        (OPAQUE_ALIAS, "zai-org/GLM-5.3-Flash"),
        (KIMI_ALIAS, "zai-org/GLM-5.3-Flash"),
        ("zai-org/GLM-5.3-responses-public", OPAQUE_CHECKPOINT),
        (GLM_TO_DEEPSEEK, "deepseek-v4-pro"),
    ]);

    for model in [
        "zai-org/GLM-5.3",
        "zai-org/GLM-5.3-Flash",
        "glm-5.3",
        "glm5.3",
        "glm_5.3",
        "glm-5-3",
        "glm5-3",
        OPAQUE_ALIAS,
        KIMI_ALIAS,
        OPAQUE_CHECKPOINT,
        "zai-org/GLM-5.3-responses-public",
    ] {
        let req = responses_request(model, Some(json!({"effort": "none"})));
        let err = req
            .validate()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(
            err.contains("invalid reasoning.effort"),
            "{model} with effort=none: {err}"
        );
        for effort in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            let req = responses_request(model, Some(json!({"effort": effort})));
            assert!(req.validate().is_ok(), "{model} {effort}");
        }
        assert!(responses_request(model, Some(json!({}))).validate().is_ok());
        assert!(responses_request(model, None).validate().is_ok());
    }

    for model in [
        "zai-org/GLM-5.2",
        "glm-5",
        "zai-org/GLM-4.6",
        "glm-5.30",
        "zai-org/GLM-5-Next",
        "gpt-5.4",
        "openai/gpt-oss-20b",
        "deepseek-v4.1-flash",
        "MiniMax-M3",
        "local-model",
        GLM_TO_DEEPSEEK,
    ] {
        let req = responses_request(model, Some(json!({"effort": "none"})));
        assert!(req.validate().is_ok(), "{model} must allow effort=none");
    }
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn glm53_responses_validated_json_refuses_none_with_bad_request() {
    use axum::{
        body::Body,
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    async fn extract(
        body: serde_json::Value,
    ) -> Result<ResponsesRequest, (StatusCode, serde_json::Value)> {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .expect("http request");
        match ValidatedJson::<ResponsesRequest>::from_request(req, &()).await {
            Ok(ValidatedJson(parsed)) => Ok(parsed),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body");
                Err((status, serde_json::from_slice(&bytes).expect("json error")))
            }
        }
    }

    let (status, error) = extract(json!({
        "model": "zai-org/GLM-5.3",
        "input": "hi",
        "reasoning": {"effort": "none"}
    }))
    .await
    .expect_err("GLM-5.3 Responses must refuse reasoning.effort none");
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");
    assert_eq!(
        error["error"]["code"], "reasoning_effort_not_allowed",
        "{error}"
    );
    assert_eq!(error["error"]["param"], "reasoning.effort", "{error}");

    assert!(extract(json!({
        "model": "zai-org/GLM-5.3",
        "input": "hi",
        "reasoning": {"effort": "medium"}
    }))
    .await
    .is_ok());
    assert!(extract(json!({
        "model": "zai-org/GLM-5.2",
        "input": "hi",
        "reasoning": {"effort": "none"}
    }))
    .await
    .is_ok());
}
