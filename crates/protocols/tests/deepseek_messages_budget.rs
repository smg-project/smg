//! DeepSeek accepts but ignores Messages thinking budgets; other models keep theirs.

use openai_protocol::{
    messages::{
        validate_with_betas, CountMessageTokensRequest, CreateMessageRequest, MessagesBetas,
        ThinkingConfig,
    },
    profile::ProviderProfile,
};
use serde_json::{json, Value};
use validator::Validate;

fn body(model: &str, budget: Option<Value>) -> Value {
    let mut body = json!({
        "model": model, "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hello"}],
        "thinking": {"type": "enabled"}
    });
    if let Some(budget) = budget {
        body["thinking"]["budget_tokens"] = budget;
    }
    body
}

fn creates(body: &Value) -> bool {
    let Ok(request) = serde_json::from_value::<CreateMessageRequest>(body.clone()) else {
        return false;
    };
    request.validate().is_ok() && validate_with_betas(&request, MessagesBetas::default()).is_ok()
}

fn counts(body: &Value) -> bool {
    serde_json::from_value::<CountMessageTokensRequest>(body.clone())
        .is_ok_and(|request| request.validate().is_ok())
}

#[test]
fn deepseek_messages_budget_is_optional_nullable_nonnegative_and_ignored() {
    for budget in [
        None,
        Some(Value::Null),
        Some(json!(0)),
        Some(json!(1)),
        Some(json!(1023)),
        Some(json!(1024)),
        Some(json!(2048)),
        Some(json!(u32::MAX)),
        Some(json!(u64::MAX)),
    ] {
        let body = body("deepseek-flash", budget);
        assert!(creates(&body), "{body}");
        assert!(counts(&body), "{body}");
    }
}

#[test]
fn other_messages_models_keep_the_required_u32_shape_and_creation_bounds() {
    for model in ["claude-sonnet-4-5", "opaque-model", "deepseek-chat"] {
        for budget in [
            None,
            Some(Value::Null),
            Some(json!(u64::from(u32::MAX) + 1)),
        ] {
            let body = body(model, budget);
            assert!(!creates(&body), "{body}");
            assert!(!counts(&body), "{body}");
        }
        for budget in [0, 1, 1023, 1024, u32::MAX] {
            let body = body(model, Some(json!(budget)));
            assert!(!creates(&body), "floor or max bound: {body}");
            assert!(counts(&body), "count retains only the shape rule: {body}");
        }
        let mut valid = body(model, Some(json!(1024)));
        valid["max_tokens"] = json!(2048);
        assert!(creates(&valid), "{valid}");
    }
}

#[test]
fn ignored_budgets_still_reject_negative_and_noninteger_values() {
    for model in ["deepseek-flash", "claude-sonnet-4-5"] {
        for budget in [json!(-1), json!(1.5), json!(true), json!("1024")] {
            let body = body(model, Some(budget));
            assert!(!creates(&body), "{body}");
            assert!(!counts(&body), "{body}");
        }
    }
}

#[test]
fn the_interleaved_beta_keeps_its_existing_generic_budget_exception() {
    let betas = MessagesBetas::from_header_values(["interleaved-thinking-2025-05-14"]);
    for budget in [1024, 2048, u32::MAX] {
        let request: CreateMessageRequest =
            serde_json::from_value(body("claude-sonnet-4-5", Some(json!(budget))))
                .expect("request");
        assert!(request.validate().is_ok());
        assert!(validate_with_betas(&request, MessagesBetas::default()).is_err());
        assert!(validate_with_betas(&request, betas).is_ok());
    }
}

#[test]
fn ignored_messages_budget_follows_the_registered_provider_contract() {
    let checkpoint = "/models/messages-budget-checkpoint";
    let alias = "messages-budget-alias";
    let foreign = "budget-test-foreign/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([
        ("deepseek-ai/DeepSeek-V4.1-Flash", checkpoint),
        (alias, checkpoint),
        (foreign, "moonshotai/Kimi-K2.5"),
    ]);
    for model in [checkpoint, alias] {
        assert_eq!(ProviderProfile::for_model(model), ProviderProfile::DeepSeek);
        for budget in [None, Some(Value::Null), Some(json!(u64::MAX))] {
            let body = body(model, budget);
            assert!(creates(&body) && counts(&body), "{body}");
        }
    }
    assert_eq!(ProviderProfile::for_model(foreign), ProviderProfile::Kimi);
    assert!(!creates(&body(foreign, None)));
    assert!(!counts(&body(foreign, None)));
}

#[test]
fn enabled_schema_and_serialization_express_an_optional_u64_budget() {
    let schema = serde_json::to_value(schemars::schema_for!(ThinkingConfig)).expect("schema JSON");
    let enabled = schema["oneOf"]
        .as_array()
        .expect("tagged variants")
        .iter()
        .find(|variant| variant["properties"]["type"]["const"] == "enabled")
        .expect("enabled variant");
    assert!(!enabled["required"]
        .as_array()
        .expect("required fields")
        .contains(&json!("budget_tokens")));
    let budget = &enabled["properties"]["budget_tokens"];
    assert_eq!(budget["format"], "uint64", "{budget}");
    let types = budget["type"].as_array().expect("nullable integer schema");
    assert!(
        types.contains(&json!("integer")) && types.contains(&json!("null")),
        "{budget}"
    );
    assert_eq!(budget["minimum"], 0, "{budget}");
    let config: ThinkingConfig =
        serde_json::from_value(json!({"type": "enabled"})).expect("optional");
    assert_eq!(
        serde_json::to_value(config).expect("serialize"),
        json!({"type": "enabled"})
    );
    let config: ThinkingConfig =
        serde_json::from_value(json!({"type": "enabled", "budget_tokens": u64::MAX})).expect("u64");
    assert_eq!(
        serde_json::to_value(config).expect("serialize")["budget_tokens"],
        json!(u64::MAX)
    );
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn the_messages_extractor_applies_budget_rules_before_streaming() {
    use axum::{
        body::Body,
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    for stream in [false, true] {
        for model in ["deepseek-flash", "claude-sonnet-4-5"] {
            for budget in [
                None,
                Some(Value::Null),
                Some(json!(0)),
                Some(json!(u64::MAX)),
            ] {
                let mut body = body(model, budget);
                body["stream"] = json!(stream);
                let request = Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("HTTP request");
                match ValidatedJson::<CreateMessageRequest>::from_request(request, &()).await {
                    Ok(_) => assert_eq!(model, "deepseek-flash", "{body}"),
                    Err(response) => {
                        assert_ne!(model, "deepseek-flash", "{body}");
                        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                            .await
                            .expect("body");
                        let error: Value = serde_json::from_slice(&bytes).expect("error JSON");
                        assert_eq!(error["error"]["type"], "invalid_request_error");
                        assert!(error["error"]["message"]
                            .as_str()
                            .expect("message")
                            .contains("budget_tokens"));
                    }
                }
            }
        }
    }
}
