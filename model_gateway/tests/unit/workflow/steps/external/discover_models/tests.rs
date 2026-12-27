use openai_protocol::worker::{ProviderType, WorkerSpec};
use smg_external_router::{known, ExternalRouterSpec};
use smg_worker::test_support::RefusedAddress;

use super::{
    fetch_models, group_models_into_cards, infer_provider_from_id, is_known_passthrough_model,
    provider_support, ModelInfo,
};
use crate::workflow::steps::local::test_support::serve_json_routes;

#[tokio::test]
async fn a_listed_model_id_with_a_control_character_fails_the_discovery() {
    let listed = serde_json::json!({ "data": [{ "id": "m\nINJECTED" }] });
    let url = serve_json_routes(vec![("/v1/models", http::StatusCode::OK, listed)]).await;

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("the listed id is refused");

    assert_eq!(err, "models[].id must not contain control characters");
}

#[tokio::test]
async fn a_refused_connection_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("nothing listens at the address");

    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn an_unparsed_answer_goes_without_the_clients_url() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server answering no JSON; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().fallback(|| async { "not json" }),
        )
        .await
        .unwrap();
    });

    let err = fetch_models(&format!("http://127.0.0.1:{port}?token=s3cret"), None, None)
        .await
        .expect_err("a body that is no JSON is a failure");
    server.abort();

    assert!(
        err.contains(&format!(
            "Failed to parse models response from http://127.0.0.1:{port}: "
        )),
        "{err}"
    );
    assert!(!err.contains("s3cret"), "{err}");
}

#[test]
fn group_models_into_cards_keeps_provider_prefixes_before_vendor_fallback() {
    let cases = [
        ("gemini/text-embedding-004", Some(ProviderType::Gemini)),
        ("claude/text-embedding-004", Some(ProviderType::Anthropic)),
        ("grok/text-embedding-004", Some(ProviderType::XAI)),
        ("o4-mini", Some(ProviderType::OpenAI)),
        ("openai/gpt-4.1", Some(ProviderType::OpenAI)),
        ("chatgpt-4o-latest", Some(ProviderType::OpenAI)),
        ("codex-mini-latest", Some(ProviderType::OpenAI)),
        ("azure/gpt-4o", Some(ProviderType::OpenAI)),
        ("openai/gpt-oss-120b", None),
        ("gpt-oss-20b", None),
        ("gpt-oss:20b", None),
        ("gpt-oss_20b", None),
        ("gpt-oss.20b", None),
        ("gpt-oss20b", None),
        ("GPT-OSS-20B", None),
        ("gpt-ossified", Some(ProviderType::OpenAI)),
        ("Qwen/Qwen2.5-Omni-7B", None),
        ("Qwen3-Omni-30B-A3B-Instruct", None),
        ("omni-moderation-latest", Some(ProviderType::OpenAI)),
        ("omni-moderation-2024-09-26", Some(ProviderType::OpenAI)),
        ("custom-local-model", None),
    ];
    let cards = group_models_into_cards(
        cases
            .iter()
            .map(|(id, _)| ModelInfo {
                id: (*id).to_owned(),
                object: "model".to_owned(),
                created: None,
                owned_by: None,
            })
            .collect(),
    );

    for (id, expected) in cases {
        let card = cards
            .iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("missing card {id}"));
        assert_eq!(card.provider, expected, "unexpected provider for {id}");
    }

    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://proxy.internal:8443",
        "runtime_type": "external",
    }))
    .expect("worker spec");
    let gemini_only: Vec<ExternalRouterSpec> = known::all()
        .into_iter()
        .map(|mut router| {
            router.compiled = router.backend == "gemini";
            router
        })
        .collect();
    let gemini_card = cards
        .into_iter()
        .find(|c| c.id == "gemini/text-embedding-004")
        .expect("gemini embedding card");
    let (routable, unroutable) =
        provider_support::partition_routable_among(&spec, vec![gemini_card], &gemini_only);
    assert_eq!(routable.len(), 1);
    assert!(unroutable.is_empty());
}

#[test]
fn is_known_passthrough_model_distinguishes_open_weights_from_unknown_aliases() {
    for (id, expected) in [
        ("grok-3", Some(ProviderType::XAI)),
        ("gpt-4o", Some(ProviderType::OpenAI)),
        ("omni-moderation-latest", Some(ProviderType::OpenAI)),
        ("claude-3-5-sonnet", Some(ProviderType::Anthropic)),
        ("gemini-2.5-pro", Some(ProviderType::Gemini)),
    ] {
        assert_eq!(infer_provider_from_id(id), expected, "{id}");
        assert!(!is_known_passthrough_model(id), "{id}");
    }

    for id in [
        "Qwen/Qwen2.5-Omni-7B",
        "Qwen3-Omni-30B-A3B-Instruct",
        "hf:Qwen/Qwen2.5-Omni-7B",
        "meta-llama/Llama-3.3-70B-Instruct",
        "mistralai/Mistral-Small-3.1-24B-Instruct",
        "open-mistral-7b",
        "deepseek-ai/DeepSeek-V3",
        "google/gemma-3-27b-it",
        "microsoft/Phi-4",
        "phi3-mini",
        "01-ai/Yi-1.5-34B-Chat",
        "openai/gpt-oss-120b",
        "gpt-oss-20b",
        "gpt-oss:20b",
        "gpt-oss_20b",
        "gpt-oss.20b",
        "gpt-oss20b",
        "GPT-OSS-20B",
        "moonshotai/Kimi-K2-Instruct",
        "MiniMaxAI/MiniMax-M1-80k",
        "zai-org/GLM-4.5",
    ] {
        assert_eq!(infer_provider_from_id(id), None, "{id}");
        assert!(
            is_known_passthrough_model(id),
            "expected known passthrough for {id}"
        );
    }

    for id in [
        "private-xai-v2",
        "private-ant-v2",
        "custom-local-model",
        "phishing-detector",
        "phi-internal",
        "yi-custom",
        "yi3-custom",
        "zaire-model",
    ] {
        assert_eq!(infer_provider_from_id(id), None, "{id}");
        assert!(
            !is_known_passthrough_model(id),
            "expected unknown alias for {id}"
        );
    }
}
