//! DeepSeek Messages uses tighter stop limits than generic engine requests.
#![expect(clippy::expect_used, reason = "test fixtures and expected refusals")]

use openai_protocol::{
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    profile::ProviderProfile,
};
use serde_json::{json, Value};
use validator::Validate;

fn body(model: &str, stops: Value) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 64,
        "stop_sequences": stops
    })
}

fn accepts(model: &str, stops: Value) -> bool {
    serde_json::from_value::<CreateMessageRequest>(body(model, stops))
        .expect("well-formed request")
        .validate()
        .is_ok()
}

#[test]
fn deepseek_messages_stop_count_is_at_most_sixteen() {
    for model in [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-ai/DeepSeek-V4.1-Flash",
    ] {
        for count in [0, 1, 16] {
            assert!(
                accepts(model, json!(vec!["stop"; count])),
                "{model}/{count}"
            );
        }
        for count in [17, 64, 65] {
            assert!(
                !accepts(model, json!(vec!["stop"; count])),
                "{model}/{count}"
            );
        }
        assert!(accepts(model, Value::Null), "{model}");
    }
}

#[test]
fn deepseek_messages_stop_length_counts_utf8_bytes() {
    for stop in ["a".repeat(512), "é".repeat(256), "😀".repeat(128)] {
        assert!(accepts("deepseek-flash", json!([stop])));
    }
    for stop in [
        "a".repeat(513),
        format!("{}a", "é".repeat(256)),
        format!("{}a", "😀".repeat(128)),
    ] {
        assert!(!accepts("deepseek-flash", json!([stop])));
    }
}

#[test]
fn other_messages_models_keep_the_existing_stop_limits() {
    for model in ["claude-sonnet-4-5", "opaque-model", "deepseek-chat"] {
        assert!(accepts(model, json!(vec!["stop"; 64])), "{model}");
        assert!(!accepts(model, json!(vec!["stop"; 65])), "{model}");
        assert!(accepts(model, json!(["é".repeat(512)])), "{model}");
        assert!(!accepts(model, json!(["a".repeat(1025)])), "{model}");
    }
    for model in ["deepseek-flash", "opaque-model"] {
        for stop in ["", " \t\n"] {
            assert!(!accepts(model, json!([stop])), "{model}");
        }
    }
}

#[test]
fn messages_stop_limits_follow_registered_alias_contracts() {
    let checkpoint = "/models/messages-stop-checkpoint";
    let alias = "messages-stop-public-alias";
    let misleading_alias = "stop-test-foreign/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([
        ("deepseek-v4.1-flash", checkpoint),
        (alias, checkpoint),
        (misleading_alias, "moonshotai/Kimi-K2.5"),
    ]);
    for model in [checkpoint, alias] {
        assert_eq!(ProviderProfile::for_model(model), ProviderProfile::DeepSeek);
        assert!(!accepts(model, json!(vec!["stop"; 17])));
        assert!(!accepts(model, json!(["a".repeat(513)])));
    }
    assert_eq!(
        ProviderProfile::for_model(misleading_alias),
        ProviderProfile::Kimi
    );
    assert!(accepts(misleading_alias, json!(vec!["stop"; 64])));
    assert!(accepts(misleading_alias, json!(["a".repeat(1024)])));
}

#[test]
fn count_tokens_does_not_apply_generation_stop_limits() {
    let request: CountMessageTokensRequest =
        serde_json::from_value(body("deepseek-flash", json!(vec!["a".repeat(513); 17])))
            .expect("count request");
    assert!(request.validate().is_ok());
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn invalid_deepseek_stops_are_refused_before_streaming() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use openai_protocol::validated::ValidatedJson;

    for stream in [false, true] {
        for (stops, code, limit) in [
            (json!(vec!["stop"; 17]), "too_many_stop_sequences", "16"),
            (json!(["a".repeat(513)]), "stop_sequence_too_long", "512"),
        ] {
            let mut body = body("deepseek-flash", stops);
            body["stream"] = json!(stream);
            let request = Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("HTTP request");
            let Err(response) =
                ValidatedJson::<CreateMessageRequest>::from_request(request, &()).await
            else {
                panic!("invalid stop passed extraction: stream={stream}");
            };
            assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("error body");
            let response: Value = serde_json::from_slice(&bytes).expect("error JSON");
            assert_eq!(
                response["error"]["type"], "invalid_request_error",
                "{response}"
            );
            assert_eq!(response["error"]["code"], code, "{response}");
            let message = response["error"]["message"].as_str().expect("message");
            assert!(message.contains("stop_sequences"), "{message}");
            assert!(message.contains(limit), "{message}");
        }
    }
}
