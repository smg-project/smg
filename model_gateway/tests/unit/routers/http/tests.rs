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

    const DS_ALIAS: &str = "card-alias/deepseek-v4-pro";
    const FAST_ALIAS: &str = "fast";
    let msg = |model, mut extra: Value| -> CreateMessageRequest {
        extra["model"] = json!(model);
        extra["max_tokens"] = json!(32);
        extra["messages"] = json!([{"role": "user", "content": "hi"}]);
        serde_json::from_value(extra).unwrap()
    };

    let registry = WorkerRegistry::new();
    let glm = worker_with_model_aliases(
        "http://pinned-glm:8000",
        "glm-5.2",
        &[DS_ALIAS],
        WorkerType::Regular,
    );
    let ds = worker_with_model_aliases(
        "http://pinned-ds:8000",
        "deepseek-v4-pro",
        &[FAST_ALIAS],
        WorkerType::Regular,
    );
    registry.register(glm).unwrap();
    registry.register(Arc::clone(&ds)).unwrap();
    registry.publish_again();
    let card = ModelCard::new("deepseek-v4-pro")
        .with_alias(FAST_ALIAS)
        .with_context_length(4_096);
    assert!(registry.refresh_models(&ds, vec![card]));

    let betas = MessagesBetas::default();
    let pinned_glm = ResolvedModel {
        requested: DS_ALIAS,
        canonical: None,
    };
    let mut missing = msg(DS_ALIAS, json!({"thinking": {"type": "enabled"}}));
    assert_eq!(pinned_glm.id(), DS_ALIAS);
    assert_eq!(
        pinned_glm
            .prepare_messages(&registry, &mut missing, betas)
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );

    let pinned_ds = ResolvedModel {
        requested: FAST_ALIAS,
        canonical: None,
    };
    let mut ds_body = msg(
        FAST_ALIAS,
        json!({"top_k": 0, "output_config": {"effort": "ultra"}}),
    );
    assert_eq!(pinned_ds.id(), FAST_ALIAS);
    pinned_ds
        .prepare_messages(&registry, &mut ds_body, betas)
        .unwrap();
    assert_eq!(
        (ds_body.top_k, ds_body.reasoning_effort()),
        (None, Some("max"))
    );
    assert_eq!(registry.pinned_alias_canonical("deepseek-v4-pro"), None);
    assert_eq!(registry.pinned_alias_canonical(UNKNOWN_MODEL_ID), None);
}
