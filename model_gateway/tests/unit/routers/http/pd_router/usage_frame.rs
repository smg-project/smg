use std::sync::Mutex;

use serde_json::json;

use super::{
    tests::{create_test_pd_router, register_fleet, spawn_recording_stub, spawn_stub, Shape},
    *,
};
use crate::{
    routers::{
        common::place_request::callers::limiting_tokens_on,
        http::{
            router::usage_frame::{stream_of, streaming_worker, Writes},
            usage::CHAT_COMPLETIONS_ROUTE,
        },
    },
    tenant::TenantKey,
};

const HANDOFF: &str =
    r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;

pub(super) async fn chat_stream(router: &PDRouter, routed: &str, options: Option<Value>) -> String {
    let model = if routed == UNKNOWN_MODEL_ID {
        "m"
    } else {
        routed
    };
    let mut written = json!({
        "model": model,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    if let Some(options) = options {
        written["stream_options"] = options;
    }
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let response = router
        .route_chat(None, &tenant, Arc::new(request), routed)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    String::from_utf8(body.expect("the body").to_vec()).expect("an event stream")
}

pub(super) fn prefill_options(sent: &Mutex<Vec<(String, Value)>>) -> Option<Value> {
    let sent = sent.lock().expect("the sent bodies");
    let mut chats = sent
        .iter()
        .filter(|(path, _)| path == CHAT_COMPLETIONS_ROUTE);
    let (_, body) = chats.next_back().expect("a chat reached the prefill");
    body.get("stream_options").cloned()
}

#[tokio::test]
async fn a_pairs_decode_is_asked_for_the_usage_frame_under_a_limit_of_tokens() {
    let asked = json!({"include_usage": true});
    let rounds = [
        (Shape::Parallel, "{}", Writes::NoMember),
        (Shape::Parallel, "{}", Writes::Null),
        (Shape::Sequential, HANDOFF, Writes::NoMember),
        (Shape::Sequential, HANDOFF, Writes::Null),
    ];
    for (shape, answer, writes) in rounds {
        let (prefill, prefill_sent) = spawn_recording_stub(answer).await;
        let (app, decode_sent) = streaming_worker(writes);
        let decode = spawn_stub(app).await;
        let router = create_test_pd_router();
        register_fleet(&router, shape, &prefill, &[decode.as_str()]);
        let unasked = stream_of(writes, false);
        let decode_options = || {
            let sent = decode_sent.lock().expect("the sent bodies");
            let body = sent.last().expect("a chat reached the decode");
            body.get("stream_options").cloned()
        };

        let chat = |options| chat_stream(&router, UNKNOWN_MODEL_ID, options);

        assert_eq!(chat(None).await, unasked, "{shape:?}");
        assert_eq!(decode_options(), None, "{shape:?}");

        limiting_tokens_on(&router.policy_registry);
        assert_eq!(chat(None).await, unasked, "{shape:?}");
        assert_eq!(decode_options(), Some(asked.clone()), "{shape:?}");
        assert_eq!(prefill_options(&prefill_sent), None, "{shape:?}");

        let read = chat(Some(asked.clone())).await;
        assert_eq!(read, stream_of(writes, true), "{shape:?}");
        assert_eq!(decode_options(), Some(asked.clone()), "{shape:?}");
    }
}
