use serde_json::json;

use super::*;

#[test]
fn set_request_model_replaces_an_existing_model_field() {
    let mut body = json!({"model": "GLM-5.2-Coding", "stream": false});
    set_request_model(&mut body, "GLM-5.2");
    assert_eq!(body, json!({"model": "GLM-5.2", "stream": false}));
}

#[test]
fn set_request_model_leaves_a_body_without_the_field_untouched() {
    let mut body = json!({"text": "Hello"});
    set_request_model(&mut body, "GLM-5.2");
    assert_eq!(body, json!({"text": "Hello"}));
}

#[test]
fn prepare_messages_resolves_pinned_alias_profile_without_changing_placement_key() {
    use axum::http::StatusCode;
    use openai_protocol::{model_card::ModelCard, UNKNOWN_MODEL_ID};
    use smg_worker::{identity::basic::WorkerType, test_support::worker_with_model_aliases};

    let registry = WorkerRegistry::new();
    let glm = worker_with_model_aliases(
        "http://pinned-glm:8000",
        "older-glm/glm-5.2",
        &["older-glm/deepseek-v4-pro"],
        WorkerType::Regular,
    );
    let ds = worker_with_model_aliases(
        "http://pinned-ds:8000",
        "deepseek-v4-pro",
        &["gpt-4o"],
        WorkerType::Regular,
    );
    registry.register(glm).unwrap();
    registry.register(Arc::clone(&ds)).unwrap();
    registry.publish_again();
    let refreshed = ModelCard::new("deepseek-v4-pro")
        .with_alias("gpt-4o")
        .with_context_length(4_096);
    assert!(registry.refresh_models(&ds, vec![refreshed]));

    for id in ["deepseek-v4-pro", "missing-model", UNKNOWN_MODEL_ID] {
        assert_eq!(registry.pinned_alias_canonical(id), None);
    }

    for (name, pinned, temp, off, expected) in [
        ("older-glm/deepseek-v4-pro", true, 1.5, true, None),
        ("gpt-4o", true, 0.25, false, Some(1.0)),
        ("deepseek-v4-pro", false, 1.5, true, Some(1.5)),
    ] {
        let model = if pinned {
            ResolvedModel {
                requested: name,
                canonical: None,
            }
        } else {
            ResolvedModel::new(&registry, name)
        };
        assert_eq!(model.id(), name);
        let thinking = if off {
            json!({"type": "disabled"})
        } else {
            Value::Null
        };
        let mut body: CreateMessageRequest = serde_json::from_value(json!({
            "model": name, "max_tokens": 32, "temperature": temp, "thinking": thinking,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let res = model.prepare_messages(&registry, &mut body);
        match expected {
            Some(t) => {
                res.unwrap();
                assert_eq!(body.temperature, Some(t), "{name}");
            }
            None => assert_eq!(res.unwrap_err().status(), StatusCode::BAD_REQUEST, "{name}"),
        }
    }
}
