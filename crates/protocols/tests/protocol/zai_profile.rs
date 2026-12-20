use openai_protocol::{
    chat::ChatCompletionRequest,
    profile::ProviderProfile,
    responses::{ReasoningEffort, ResponsesRequest},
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
        assert!(req.validate().is_ok(), "{model} defers live alias check");
        let err = ProviderProfile::resolve_responses_effort(
            &req.model,
            None,
            req.reasoning.and_then(|r| r.effort).expect("effort"),
        )
        .expect_err("GLM-5.3 must refuse reasoning.effort none");
        assert_eq!(err.code, "reasoning_effort_not_allowed", "{model}: {err}");
        assert_eq!(
            err.params.get("field").and_then(serde_json::Value::as_str),
            Some("reasoning.effort"),
            "{model}: {err}"
        );
        for (wire, expected) in [
            ("minimal", ReasoningEffort::Low),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::High),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::Max),
            ("max", ReasoningEffort::Max),
        ] {
            let req = responses_request(model, Some(json!({"effort": wire})));
            assert!(req.validate().is_ok(), "{model} {wire}");
            let effort = req.reasoning.and_then(|r| r.effort).expect("effort");
            assert_eq!(
                ProviderProfile::resolve_responses_effort(&req.model, None, effort),
                Ok(expected),
                "{model} {wire}"
            );
        }
        let default_req = responses_request(model, Some(json!({})));
        let default_effort = default_req
            .reasoning
            .and_then(|r| r.effort)
            .expect("default");
        assert_eq!(
            ProviderProfile::resolve_responses_effort(&default_req.model, None, default_effort),
            Ok(ReasoningEffort::High),
            "{model} default"
        );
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
        assert_eq!(
            ProviderProfile::resolve_responses_effort(&req.model, None, ReasoningEffort::None),
            Ok(ReasoningEffort::None),
            "{model} must allow effort=none"
        );
    }

    assert_eq!(
        ProviderProfile::resolve_responses_effort(
            "zai-org/GLM-5.3",
            Some("deepseek-v4-pro"),
            ReasoningEffort::None,
        ),
        Ok(ReasoningEffort::None)
    );
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn glm53_responses_validated_json_defers_effort_check_to_live_alias_resolution() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use openai_protocol::validated::ValidatedJson;

    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "zai-org/GLM-5.3",
                "input": "hi",
                "reasoning": {"effort": "none"}
            })
            .to_string(),
        ))
        .expect("http request");
    let ValidatedJson(parsed) = ValidatedJson::<ResponsesRequest>::from_request(req, &())
        .await
        .expect("ValidatedJson must not reject before worker-card alias resolution");
    let err = ProviderProfile::resolve_responses_effort(
        &parsed.model,
        None,
        parsed.reasoning.and_then(|r| r.effort).expect("effort"),
    )
    .expect_err("unaliased GLM-5.3 refuses none");
    assert_eq!(err.code, "reasoning_effort_not_allowed");
    assert_eq!(
        err.params.get("field").and_then(serde_json::Value::as_str),
        Some("reasoning.effort")
    );
}
