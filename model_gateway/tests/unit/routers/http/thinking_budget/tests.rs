use serde_json::json;

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[test]
fn thinking_token_budget_uses_the_selected_http_wire() {
    for budget in [-1, 0, 64] {
        let canonical = json!({"thinking_token_budget":budget, "custom_params":{"sibling":42}});
        let nested = json!({"custom_params":{"thinking_budget":budget,"sibling":42}});
        let both = json!({"thinking_token_budget":budget,"custom_params":{"thinking_budget":7,"sibling":42}});
        let aligned = json!({"thinking_token_budget":budget,"custom_params":{"thinking_budget":budget,"sibling":42}});
        for (input, passthrough) in [
            (&canonical, &canonical),
            (&nested, &nested),
            (&both, &aligned),
        ] {
            let mut chat = json!({"model":"m","messages":[]});
            chat.as_object_mut()
                .unwrap()
                .extend(input.as_object().unwrap().clone());
            let mut chat = serde_json::from_value(chat).unwrap();
            super::super::ResolvedModel {
                requested: "m",
                canonical: None,
            }
            .prepare_chat(&mut chat)
            .unwrap();
            for (runtime, expected) in [
                (RuntimeType::Sglang, &nested),
                (RuntimeType::Vllm, &canonical),
                (RuntimeType::Trtllm, &canonical),
                (RuntimeType::Generic, passthrough),
                (RuntimeType::Unspecified, passthrough),
            ] {
                let worker = BasicWorkerBuilder::new("http://worker")
                    .runtime_type(runtime)
                    .build();
                let bytes = super::super::request_body::serialize_request_body_with_edits(
                    &chat,
                    None,
                    &worker,
                    None,
                    true,
                    Some(budget),
                )
                .unwrap();
                let sent: Value = serde_json::from_slice(&bytes).unwrap();
                for key in [TOP, "custom_params"] {
                    assert_eq!(sent.get(key), expected.get(key), "{runtime:?}: {input}");
                }
            }
        }
    }
}

#[test]
fn thinking_token_budget_removes_only_the_alias_for_strict_http_servers() {
    let trt = BasicWorkerBuilder::new("http://worker")
        .runtime_type(RuntimeType::Trtllm)
        .build();
    let input = json!({"custom_params":{"thinking_budget":0}});
    let bytes = super::super::request_body::serialize_request_body_with_edits(
        &input,
        None,
        &trt,
        None,
        true,
        Some(0),
    )
    .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({"thinking_token_budget":0})
    );
}
