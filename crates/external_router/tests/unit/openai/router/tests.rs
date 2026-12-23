use openai_protocol::worker::ProviderType;

use super::resolve_api_provider;
use crate::{
    header_utils::ApiProvider,
    test_support::{http_client, StubWorker},
};

#[test]
fn resolve_api_provider_uses_declared_default_provider_over_url() {
    for url in [
        "https://proxy.internal/v1/responses",
        "https://api.anthropic.com/v1/responses",
    ] {
        for (declared, expected) in [
            (ProviderType::Anthropic, ApiProvider::Anthropic),
            (ProviderType::XAI, ApiProvider::Xai),
            (ProviderType::OpenAI, ApiProvider::OpenAi),
            (ProviderType::Gemini, ApiProvider::Gemini),
            (
                ProviderType::Custom("oci".to_string()),
                ApiProvider::Generic,
            ),
        ] {
            let worker =
                StubWorker::with_provider(url, http_client(), None, Some(declared.clone()));
            assert_eq!(
                resolve_api_provider(worker.as_ref(), url),
                expected,
                "{url} {declared:?}"
            );
        }
    }
}

#[test]
fn resolve_api_provider_falls_back_to_url_when_default_provider_is_none() {
    for (url, expected) in [
        (
            "https://api.anthropic.com/v1/responses",
            ApiProvider::Anthropic,
        ),
        ("https://api.x.ai/v1/responses", ApiProvider::Xai),
        ("https://api.openai.com/v1/responses", ApiProvider::OpenAi),
        (
            "https://generativelanguage.googleapis.com/v1/responses",
            ApiProvider::Gemini,
        ),
        ("https://proxy.internal/v1/responses", ApiProvider::Generic),
    ] {
        let worker = StubWorker::at(url);
        assert_eq!(
            resolve_api_provider(worker.as_ref(), url),
            expected,
            "{url}"
        );
    }
}

#[test]
fn resolve_api_provider_ignores_conflicting_model_provider() {
    let url = "https://proxy.internal/v1/chat/completions";
    for (default_provider, model_provider, expected) in [
        (
            Some(ProviderType::Anthropic),
            Some(ProviderType::OpenAI),
            ApiProvider::Anthropic,
        ),
        (
            Some(ProviderType::OpenAI),
            Some(ProviderType::Anthropic),
            ApiProvider::OpenAi,
        ),
        (None, Some(ProviderType::Anthropic), ApiProvider::Generic),
    ] {
        let worker = StubWorker::with_providers(
            url,
            http_client(),
            None,
            default_provider.clone(),
            model_provider.clone(),
        );
        assert_eq!(
            resolve_api_provider(worker.as_ref(), url),
            expected,
            "default={default_provider:?} model={model_provider:?}"
        );
    }
}
