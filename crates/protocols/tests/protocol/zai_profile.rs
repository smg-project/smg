use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, validated::Normalizable,
};
use serde_json::{json, Value};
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
fn chat_request(model: &str, extra: Value) -> ChatCompletionRequest {
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}]
    });
    body.as_object_mut()
        .expect("json object")
        .extend(extra.as_object().expect("extra fields object").clone());
    serde_json::from_value(body).expect("chat request")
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
fn glm54_and_glm_loop_map_efforts_force_thinking_and_apply_flash_sampling() {
    const ALIAS: &str = "opaque-glm54-integration-alias";
    let zai = ProviderProfile::Zai;
    let normalized = |model: &str, extra: Value| {
        let mut req = chat_request(model, extra);
        req.normalize();
        req
    };

    for model in ["zai-org/GLM-5.4", "org/GLM_LOOP"] {
        assert_eq!(ProviderProfile::for_model(model), zai, "{model}");
        assert!(zai.supports_chat_tool_references(model), "{model}");

        let req = normalized(model, json!({}));
        assert_eq!(
            (req.temperature, req.top_p),
            (Some(1.0), Some(0.95)),
            "{model}"
        );
        assert!(req.validate().is_ok(), "{model}");

        let req = normalized(model, json!({"do_sample": false, "temperature": 0.7}));
        assert_eq!(
            (req.temperature, req.top_p, req.top_k),
            (Some(0.0), Some(1.0), Some(1))
        );
        assert!(req.validate().is_ok(), "{model}");

        assert!(normalized(model, json!({"thinking": {"type": "disabled"}}))
            .validate()
            .is_err());
        assert!(normalized(model, json!({"reasoning_effort": "high"}))
            .validate()
            .is_ok());

        for (alias, mapped) in [("minimal", "low"), ("medium", "high"), ("xhigh", "max")] {
            let req = normalized(model, json!({"reasoning_effort": alias}));
            assert_eq!(req.reasoning_effort.as_deref(), Some(mapped), "{model}");
            assert!(req.validate().is_ok(), "{model} {alias}");
            assert_eq!(
                zai.validate_responses_reasoning_effort(model, None, alias)
                    .ok(),
                Some(mapped),
                "{model} responses {alias}"
            );
            assert_eq!(
                zai.responses_reasoning_effort(model, None, alias),
                mapped,
                "{model} responses {alias}"
            );
        }

        let resp_none = zai
            .validate_responses_reasoning_effort(model, None, "none")
            .expect_err("GLM-5.4 Responses must refuse effort none");
        assert_eq!(resp_none.code, "reasoning_effort_not_allowed", "{model}");

        let req = normalized(model, json!({"reasoning_effort": "none"}));
        assert_eq!(req.reasoning_effort.as_deref(), Some("none"), "{model}");
        let err = req
            .validate()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err.contains("invalid reasoning_effort"), "{model}: {err}");
    }

    for non_match in ["glm-5.40", "glm_looping"] {
        assert!(!zai.supports_chat_tool_references(non_match), "{non_match}");
        assert!(
            zai.validate_responses_reasoning_effort(non_match, None, "none")
                .is_ok(),
            "{non_match}"
        );
        let req = normalized(
            non_match,
            json!({"thinking": {"type": "disabled"}, "reasoning_effort": "none"}),
        );
        assert!(req.validate().is_ok(), "{non_match}");
    }

    let profile = ProviderProfile::for_resolved_model(ALIAS, Some("zai-org/GLM-5.4"));
    assert_eq!(profile, zai);
    let resp_alias_none = profile
        .validate_responses_reasoning_effort(ALIAS, Some("zai-org/GLM-5.4"), "none")
        .expect_err("aliased GLM-5.4 Responses must refuse effort none");
    assert_eq!(resp_alias_none.code, "reasoning_effort_not_allowed");
    let mut req = normalized(ALIAS, json!({"reasoning_effort": "medium"}));
    assert!(profile
        .prepare_resolved_chat(&mut req, ALIAS, Some("zai-org/GLM-5.4"))
        .is_ok());
    assert_eq!((req.temperature, req.top_p), (Some(1.0), Some(0.95)));
    assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    assert!(profile.supports_chat_tool_references_for(&req));

    let mut bad = normalized(ALIAS, json!({"reasoning_effort": "none"}));
    let err = profile
        .prepare_resolved_chat(&mut bad, ALIAS, Some("zai-org/GLM-5.4"))
        .expect_err("none effort must fail on live GLM-5.4 target");
    assert_eq!(err.code, "reasoning_effort_not_allowed");
}
