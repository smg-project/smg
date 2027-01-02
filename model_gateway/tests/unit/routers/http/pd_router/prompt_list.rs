use serde_json::json;

use super::{
    tests::{
        create_test_pd_router, moriio_call, register_moriio_pair_with, sequential_pair,
        spawn_recording_stub, CONCURRENT_WRITE,
    },
    *,
};
use crate::{routers::grpc::backend_client::BasicWorkerBuilder, tenant::TenantKey};

const HANDOFF: &str = r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_request_id":"cmpl-p-0","remote_block_ids":[1,2]}}"#;

/// The bodies the prefill and the decode side of a vLLM pair receive for one completions request.
async fn sides_of(prompt: Value) -> [Vec<(String, Value)>; 2] {
    sides_of_pair(prompt, None).await
}

async fn sides_of_pair(prompt: Value, connector: Option<&str>) -> [Vec<(String, Value)>; 2] {
    let (prefill_url, prefill_seen) = spawn_recording_stub(HANDOFF).await;
    let (decode_url, decode_seen) = spawn_recording_stub(r#"{"object":"text_completion"}"#).await;
    let router = create_test_pd_router();
    let pair = match connector {
        None => sequential_pair(prefill_url, decode_url),
        Some(connector) => [
            (prefill_url, WorkerType::Prefill),
            (decode_url, WorkerType::Decode),
        ]
        .map(|(url, worker_type)| {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector(connector)
                .build();
            worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
            Arc::new(worker) as Arc<dyn Worker>
        }),
    };
    for worker in pair {
        router.worker_registry.register_or_replace(worker);
    }
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let mut body = json!({"model": "m", "max_tokens": 8});
    if let (Some(body), Some(prompt)) = (body.as_object_mut(), prompt.as_object()) {
        body.extend(prompt.clone());
    }
    let request: CompletionRequest =
        serde_json::from_value(body).expect("valid completion request");
    let response = router
        .route_completion(None, &tenant, request, UNKNOWN_MODEL_ID)
        .await;
    assert_eq!(response.status(), StatusCode::OK, "{prompt}");
    [prefill_seen, decode_seen].map(|seen| {
        std::mem::take(
            &mut *seen
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    })
}

#[tokio::test]
async fn vllm_pd_several_prompts_skip_the_prefill_side() {
    for prompt in [
        json!({"prompt": ["the cat sat", "two plus two"]}),
        json!({"prompt": [[1, 2, 3], [4, 5]]}),
        json!({"prompt": "the cat sat", "prompt_embeds": "AAAA"}),
        json!({"prompt": "the cat sat", "prompt_embeds": ["AAAA", "BBBB"]}),
    ] {
        let [prefill, decode] = sides_of(prompt.clone()).await;
        assert!(prefill.is_empty(), "{prompt}: no prefill side");
        assert_eq!(decode.len(), 1, "{prompt}: one decode request");
        assert_eq!(decode[0].1.get("prompt"), prompt.get("prompt"), "{prompt}");
        assert_eq!(decode[0].1.get("kv_transfer_params"), None, "{prompt}");
    }
}

#[tokio::test]
async fn vllm_pd_one_prompt_keeps_the_handoff() {
    for prompt in [
        json!({"prompt": "the cat sat"}),
        json!({"prompt": ["the cat sat"]}),
        json!({"prompt": [1, 2, 3]}),
        json!({"prompt": [[1, 2, 3]]}),
    ] {
        let [prefill, decode] = sides_of(prompt.clone()).await;
        assert_eq!(prefill.len(), 1, "{prompt}: one prefill request");
        assert_eq!(
            prefill[0].1.pointer("/kv_transfer_params/do_remote_decode"),
            Some(&json!(true)),
            "{prompt}"
        );
        assert_eq!(decode.len(), 1, "{prompt}: one decode request");
        assert_eq!(
            decode[0].1.pointer("/kv_transfer_params/remote_request_id"),
            Some(&json!("cmpl-p-0")),
            "{prompt}"
        );
    }
}

#[tokio::test]
async fn vllm_pd_several_prompts_keep_a_store_prefill() {
    let prompt = json!({"prompt": ["the cat sat", "two plus two"]});
    let [prefill, decode] = sides_of_pair(prompt.clone(), Some("MooncakeStoreConnector")).await;
    assert_eq!(prefill.len(), 1, "the store prefill still runs");
    assert_eq!(prefill[0].1.get("prompt"), prompt.get("prompt"));
    assert_eq!(decode.len(), 1, "one decode request");
    assert_eq!(decode[0].1.get("prompt"), prompt.get("prompt"));
}

#[tokio::test]
async fn vllm_pd_moriio_refuses_a_prompt_beside_prompt_embeds() {
    // `moriio_call` adds the prompt "hi": with one embeds entry, vLLM runs two engine requests.
    for (mode, decode_labels) in [("read", &[][..]), ("write", &[CONCURRENT_WRITE][..])] {
        for embeds in [json!(["AAAA"]), json!("AAAA")] {
            let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
            let (decode_url, decode_seen) = spawn_recording_stub("{}").await;
            let router = create_test_pd_router();
            register_moriio_pair_with(
                &router,
                (prefill_url, Some(mode)),
                (decode_url, mode),
                decode_labels,
            );
            let case = format!("{mode} {decode_labels:?} {embeds}");

            let extra = json!({"prompt_embeds": embeds});
            let response = moriio_call(&router, "/v1/completions", None, &extra).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{case}");
            let code = response.headers().get(error::HEADER_X_SMG_ERROR_CODE);
            assert_eq!(
                code.and_then(|code| code.to_str().ok()),
                Some("moriio_fanout_unsupported"),
                "{case}"
            );
            for (side, seen) in [("prefill", prefill_seen), ("decode", decode_seen)] {
                let seen = seen
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert!(seen.is_empty(), "{case}: no {side} call");
            }
        }
    }
}
