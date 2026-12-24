use std::sync::Arc;

use axum::http::HeaderMap;
use openai_protocol::{model_type::Endpoint, worker::ProviderType};

use super::resolve_provider;
use crate::{
    openai::provider::ProviderRegistry,
    test_support::http_client,
    worker::{ExternalWorker, LoadHold},
};

#[derive(Debug)]
struct OverrideProviderWorker {
    spec_provider: Option<ProviderType>,
    effective_provider: Option<ProviderType>,
}

impl ExternalWorker for OverrideProviderWorker {
    fn url(&self) -> &str {
        "https://proxy.example.com"
    }

    fn redacted_url(&self) -> &str {
        "https://proxy.example.com"
    }

    fn api_key(&self) -> Option<&String> {
        None
    }

    fn model_id(&self) -> &str {
        "custom-model"
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn provider_for_model(&self, _model_id: &str) -> Option<&ProviderType> {
        self.spec_provider.as_ref()
    }

    fn effective_provider_for_model(&self, _model_id: &str) -> Option<ProviderType> {
        self.effective_provider.clone()
    }

    fn record_outcome(&self, _status_code: u16) {}

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::new(http_client())
    }

    fn hold_load(&self, _headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }
}

#[derive(Debug)]
struct SpecOnlyWorker {
    spec_provider: Option<ProviderType>,
}

impl ExternalWorker for SpecOnlyWorker {
    fn url(&self) -> &str {
        "https://spec.example.com"
    }

    fn redacted_url(&self) -> &str {
        "https://spec.example.com"
    }

    fn api_key(&self) -> Option<&String> {
        None
    }

    fn model_id(&self) -> &str {
        "custom-model"
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn provider_for_model(&self, _model_id: &str) -> Option<&ProviderType> {
        self.spec_provider.as_ref()
    }

    fn record_outcome(&self, _status_code: u16) {}

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::new(http_client())
    }

    fn hold_load(&self, _headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }
}

#[test]
fn resolve_provider_prefers_effective_provider_override_over_spec_and_name_heuristic() {
    let registry = ProviderRegistry::new();

    let discovered = OverrideProviderWorker {
        spec_provider: None,
        effective_provider: Some(ProviderType::XAI),
    };
    assert_eq!(
        resolve_provider(&registry, &discovered, "custom-model").provider_type(),
        ProviderType::XAI,
        "effective provider must override empty spec provider"
    );

    let overridden = OverrideProviderWorker {
        spec_provider: Some(ProviderType::OpenAI),
        effective_provider: Some(ProviderType::Gemini),
    };
    assert_eq!(
        resolve_provider(&registry, &overridden, "gpt-4o").provider_type(),
        ProviderType::Gemini,
        "effective provider must beat spec provider and model-name heuristic"
    );

    let custom = OverrideProviderWorker {
        spec_provider: Some(ProviderType::OpenAI),
        effective_provider: Some(ProviderType::Custom("azure".to_owned())),
    };
    assert!(
        Arc::ptr_eq(
            &resolve_provider(&registry, &custom, "gpt-4o"),
            &registry.default_provider_arc()
        ),
        "unregistered custom effective provider falls back to default passthrough"
    );

    let default_impl = SpecOnlyWorker {
        spec_provider: Some(ProviderType::XAI),
    };
    assert_eq!(
        resolve_provider(&registry, &default_impl, "custom-model").provider_type(),
        ProviderType::XAI,
        "ExternalWorker default effective_provider_for_model falls back to provider_for_model"
    );

    let fallback = SpecOnlyWorker {
        spec_provider: None,
    };
    assert_eq!(
        resolve_provider(&registry, &fallback, "grok-3").provider_type(),
        ProviderType::XAI,
        "missing effective provider falls back to model-name heuristic"
    );
    let resolved_default = resolve_provider(&registry, &fallback, "custom-model");
    assert!(
        Arc::ptr_eq(&resolved_default, &registry.default_provider_arc()),
        "unrecognized model must fall back to the default passthrough provider"
    );
    let mut passthrough_payload = serde_json::json!({"model": "custom-model", "rid": "req-1"});
    resolved_default
        .transform_request(&mut passthrough_payload, Endpoint::Chat)
        .expect("default passthrough transform succeeds");
    assert_eq!(
        passthrough_payload
            .get("rid")
            .and_then(serde_json::Value::as_str),
        Some("req-1"),
        "default passthrough provider must preserve SGLang fields"
    );

    let resolved_openai = resolve_provider(&registry, &fallback, "gpt-4o");
    assert!(
        !Arc::ptr_eq(&resolved_openai, &registry.default_provider_arc()),
        "recognized OpenAI model must resolve to OpenAIProvider, not default passthrough"
    );
    let mut openai_payload = serde_json::json!({"model": "gpt-4o", "rid": "req-1"});
    resolved_openai
        .transform_request(&mut openai_payload, Endpoint::Chat)
        .expect("OpenAI provider transform succeeds");
    assert!(
        openai_payload.get("rid").is_none(),
        "OpenAIProvider must strip SGLang-only fields"
    );
}

#[test]
fn resolve_provider_keeps_bare_gpt_oss_on_default_passthrough() {
    let registry = ProviderRegistry::new();
    let fallback = SpecOnlyWorker {
        spec_provider: None,
    };

    for model in [
        "gpt-oss",
        "gpt-oss-20b",
        "gpt-oss-120b",
        "GPT-OSS-20B",
        "gpt-oss:20b",
        "openai/gpt-oss-120b",
    ] {
        let resolved = resolve_provider(&registry, &fallback, model);
        assert!(
            Arc::ptr_eq(&resolved, &registry.default_provider_arc()),
            "{model} must resolve to default passthrough provider"
        );
        let mut payload = serde_json::json!({
            "model": model,
            "top_k": 5,
            "regex": "[a-z]+"
        });
        resolved
            .transform_request(&mut payload, Endpoint::Chat)
            .expect("passthrough transform succeeds");
        assert_eq!(payload["top_k"], 5, "top_k stripped for {model}: {payload}");
        assert_eq!(
            payload["regex"], "[a-z]+",
            "regex stripped for {model}: {payload}"
        );
    }

    let resolved_openai = resolve_provider(&registry, &fallback, "gpt-4o");
    assert!(!Arc::ptr_eq(
        &resolved_openai,
        &registry.default_provider_arc()
    ));
    let mut openai_payload = serde_json::json!({
        "model": "gpt-4o",
        "top_k": 5,
        "regex": "[a-z]+"
    });
    resolved_openai
        .transform_request(&mut openai_payload, Endpoint::Chat)
        .expect("OpenAI provider transform succeeds");
    assert!(openai_payload.get("top_k").is_none(), "{openai_payload}");
    assert!(openai_payload.get("regex").is_none(), "{openai_payload}");
}
