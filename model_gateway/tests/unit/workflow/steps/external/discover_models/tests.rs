use openai_protocol::worker::{ProviderType, WorkerSpec};
use smg_external_router::{known, ExternalRouterSpec};
use smg_worker::test_support::RefusedAddress;

use super::{fetch_models, group_models_into_cards, provider_support, ModelInfo};
use crate::workflow::steps::local::test_support::serve_json_routes;

/// A model id the provider lists is refused like one a request carries:
/// the discovery fails with the door's sentence, which does not repeat
/// the id.
#[tokio::test]
async fn a_listed_model_id_with_a_control_character_fails_the_discovery() {
    let listed = serde_json::json!({ "data": [{ "id": "m\nINJECTED" }] });
    let url = serve_json_routes(vec![("/v1/models", http::StatusCode::OK, listed)]).await;

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("the listed id is refused");

    assert_eq!(err, "models[].id must not contain control characters");
}

/// An address registered with a query, at a port nobody listens on: the
/// failure does not repeat the query. The HTTP client's own error text
/// ends with the request URL, the query kept.
#[tokio::test]
async fn a_refused_connection_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("nothing listens at the address");

    assert!(!err.contains("s3cret"), "{err}");
}

/// An address registered with a query that answers a body that is no
/// JSON: the failure names the address masked and does not repeat the
/// query. The HTTP client's text of a failed body read ends with the
/// request URL too.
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
