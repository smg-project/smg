use std::{collections::HashMap, time::Duration};

use async_trait::async_trait;
use once_cell::sync::Lazy;
use openai_protocol::{
    model_card::ModelCard,
    model_type::ModelType,
    worker::{is_gpt_oss_model, ProviderType},
};
use regex::Regex;
use reqwest::Client;
use serde::Deserialize;
use smg_worker::{identity::endpoint::Endpoint, workflow::WorkerKind};
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    admin::worker_service::{control_character_refusal, logged_strings},
    routers::provider_support,
    server::worker_client_builder,
    workflow::data::WorkerWorkflowData,
};

#[expect(
    clippy::expect_used,
    reason = "Lazy static initialization — reqwest::Client::build() only fails on TLS backend misconfiguration which is unrecoverable"
)]
static HTTP_CLIENT: Lazy<Client> = Lazy::new(|| {
    worker_client_builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("Failed to create HTTP client")
});

// Regex to strip date suffix: -YYYY-MM-DD or -YYYY-MM
#[expect(
    clippy::expect_used,
    reason = "Lazy static initialization — compile-time constant regex pattern cannot fail"
)]
static DATE_SUFFIX_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"-\d{4}-\d{2}(-\d{2})?$").expect("Invalid date regex"));

/// OpenAI /v1/models response format.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelsResponse {
    pub data: Vec<ModelInfo>,
    #[serde(default)]
    pub object: String,
}

/// Individual model information from /v1/models.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub object: String,
    #[serde(default)]
    pub created: Option<u64>,
    #[serde(default)]
    pub owned_by: Option<String>,
}

/// Groups model ids that differ only by a date suffix into one card each: the shortest id is the
/// primary id, the others its aliases.
pub fn group_models_into_cards(models: Vec<ModelInfo>) -> Vec<ModelCard> {
    let mut groups: HashMap<String, Vec<String>> = HashMap::new();
    for model in &models {
        let base = DATE_SUFFIX_PATTERN.replace(&model.id, "").to_string();
        groups.entry(base).or_default().push(model.id.clone());
    }

    groups
        .into_values()
        .map(|mut variants| {
            // Shortest first (the base name becomes the primary id), then alphabetical.
            variants.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));

            let primary_id = variants.remove(0);
            let aliases = variants;

            let model_type = infer_model_type_from_id(&primary_id);
            let provider = infer_provider_from_id(&primary_id);

            let mut card = ModelCard::new(&primary_id)
                .with_aliases(aliases)
                .with_model_type(model_type);

            if let Some(p) = provider {
                card = card.with_provider(p);
            }

            card
        })
        .collect()
}

/// Infers a model's type from substrings of its id; the first rule that matches wins, else LLM.
pub fn infer_model_type_from_id(id: &str) -> ModelType {
    let id_lower = id.to_lowercase();

    if id_lower.contains("embed") || id_lower.contains("ada-002") {
        return ModelType::EMBED_MODEL;
    }

    if id_lower.contains("rerank") {
        return ModelType::RERANK_MODEL;
    }

    if id_lower.starts_with("dall-e")
        || id_lower.starts_with("sora")
        || (id_lower.contains("image") && !id_lower.contains("vision"))
    {
        return ModelType::IMAGE_MODEL;
    }

    if id_lower.starts_with("tts")
        || id_lower.starts_with("whisper")
        || id_lower.contains("audio")
        || id_lower.contains("realtime")
        || id_lower.contains("transcribe")
    {
        return ModelType::AUDIO_MODEL;
    }

    if id_lower.contains("moderation") {
        return ModelType::MODERATION_MODEL;
    }

    if id_lower.contains("vision") || id_lower.contains("4o") {
        return ModelType::VISION_LLM;
    }

    if id_lower.starts_with("o1") || id_lower.starts_with("o3") {
        return ModelType::REASONING_LLM;
    }

    ModelType::LLM
}

fn has_prefix_boundary(seg: &str, prefix: &str) -> bool {
    seg.strip_prefix(prefix).is_some_and(|rest| {
        rest.as_bytes()
            .first()
            .is_none_or(|b| matches!(b, b'-' | b'_' | b'.' | b'0'..=b'9'))
    })
}

fn is_passthrough_segment(seg: &str) -> bool {
    let stem_end = seg
        .find(|c: char| matches!(c, '-' | '_' | '.' | '0'..='9'))
        .unwrap_or(seg.len());
    let (stem, rest) = seg.split_at(stem_end);
    match stem {
        "qwen" | "qwenvl" | "qwq" | "llama" | "codellama" | "mistral" | "mistralai" | "mixtral"
        | "ministral" | "codestral" | "pixtral" | "devstral" | "deepseek" | "gemma"
        | "codegemma" | "paligemma" | "functiongemma" | "kimi" | "moonshot" | "moonshotai"
        | "minimax" | "minimaxai" | "glm" | "chatglm" | "zai" | "olmo" | "nemotron"
        | "internlm" | "minicpm" | "llava" | "starcoder" | "smollm" | "hunyuan" | "baichuan"
        | "dbrx" => true,
        "phi" => rest
            .strip_prefix(['-', '_'])
            .unwrap_or(rest)
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_digit),
        "yi" => rest
            .strip_prefix(['-', '_'])
            .and_then(|s| s.as_bytes().first())
            .is_some_and(u8::is_ascii_digit),
        _ => {
            is_gpt_oss_model(seg)
                || [
                    "meta-llama",
                    "open-mistral",
                    "open-mixtral",
                    "seed-oss",
                    "z-ai",
                ]
                .iter()
                .any(|prefix| has_prefix_boundary(seg, prefix))
        }
    }
}

pub(crate) fn is_known_passthrough_model(id: &str) -> bool {
    let id_lower = id.to_lowercase();
    id_lower.split(['/', ':']).any(is_passthrough_segment)
}

pub(crate) fn infer_provider_from_id(id: &str) -> Option<ProviderType> {
    let id_lower = id.to_lowercase();

    if (id_lower.starts_with("gpt") && !is_gpt_oss_model(&id_lower))
        || id_lower.starts_with("o1")
        || id_lower.starts_with("o3")
        || id_lower.starts_with("dall-e")
        || id_lower.starts_with("whisper")
        || id_lower.starts_with("tts")
        || id_lower.starts_with("text-embedding")
        || id_lower.starts_with("babbage")
        || id_lower.starts_with("davinci")
    {
        return Some(ProviderType::OpenAI);
    }

    if id_lower.starts_with("grok") {
        return Some(ProviderType::XAI);
    }

    if id_lower.starts_with("claude") {
        return Some(ProviderType::Anthropic);
    }

    if id_lower.starts_with("gemini") {
        return Some(ProviderType::Gemini);
    }

    if openai_protocol::profile::is_openai_vendor_model(id) {
        return Some(ProviderType::OpenAI);
    }

    None
}

/// Resolve the API key to use for model discovery.
///
/// Priority: per-provider env var > config.api_key > None (wildcard).
fn resolve_discovery_api_key(
    provider: Option<&ProviderType>,
    url: &str,
    config_api_key: Option<&str>,
) -> Option<String> {
    if let Some(env_name) = provider.and_then(|p| p.admin_key_env_var()) {
        if let Some(key) = std::env::var(env_name).ok().filter(|k| !k.is_empty()) {
            debug!(
                "Using {} for model discovery on {}",
                env_name,
                Endpoint::redacted_str(url)
            );
            return Some(key);
        }
    }

    if let Some(key) = config_api_key {
        debug!(
            "Using --api-key for model discovery on {}",
            Endpoint::redacted_str(url)
        );
        return Some(key.to_string());
    }

    None
}

async fn fetch_models(
    url: &str,
    api_key: Option<&str>,
    provider: Option<&ProviderType>,
) -> Result<Vec<ModelCard>, String> {
    let base_url = url.trim_end_matches('/');
    let models_url = format!("{base_url}/v1/models");
    // The address as the failures below name it: a userinfo in it masked.
    let shown = Endpoint::redacted_str(&models_url);

    let mut req = HTTP_CLIENT.get(&models_url);
    if let Some(key) = api_key {
        if provider.is_some_and(|p| p.uses_x_api_key()) {
            req = req.header("x-api-key", key);
        } else {
            req = req.bearer_auth(key);
        }
    }

    let response = req
        .send()
        .await
        .map_err(|e| format!("Failed to connect to {shown}: {}", e.without_url()))?;

    if !response.status().is_success() {
        return Err(format!(
            "Server returned status {} from {shown}",
            response.status()
        ));
    }

    let models_response: ModelsResponse = response.json().await.map_err(|e| {
        format!(
            "Failed to parse models response from {shown}: {}",
            e.without_url()
        )
    })?;

    debug!(
        "Fetched {} raw models from {}",
        models_response.data.len(),
        Endpoint::redacted_str(url)
    );

    let model_cards = group_models_into_cards(models_response.data);
    // The ids are the provider's own report, which no door checked.
    if let Some(refusal) = control_character_refusal(model_cards.iter().flat_map(logged_strings)) {
        return Err(refusal);
    }

    debug!(
        "Grouped into {} model cards with aliases",
        model_cards.len()
    );

    Ok(model_cards)
}

/// Fetches an external worker's models from its `/v1/models` endpoint; without an API key it
/// fetches none, which leaves a wildcard worker.
pub struct DiscoverModelsStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for DiscoverModelsStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::External) {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        let provider = ProviderType::from_url(&config.url);

        let discovery_key =
            resolve_discovery_api_key(provider.as_ref(), &config.url, config.api_key.as_deref());

        if discovery_key.is_none() {
            info!(
                "No API key provided for {} - using wildcard mode (accepts any model). \
                 User's Authorization header will be forwarded to backend.",
                Endpoint::redacted_str(&config.url)
            );
            // Leave model_cards empty for wildcard mode
            return Ok(StepResult::Success);
        }

        debug!(
            "Discovering models from external endpoint {}",
            Endpoint::redacted_str(&config.url)
        );

        let model_cards = fetch_models(&config.url, discovery_key.as_deref(), provider.as_ref())
            .await
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("discover_models"),
                message: format!(
                    "Failed to discover models from {}: {}",
                    Endpoint::redacted_str(&config.url),
                    e
                ),
            })?;

        if model_cards.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("discover_models"),
                message: format!(
                    "No models discovered from {}",
                    Endpoint::redacted_str(&config.url)
                ),
            });
        }

        // A discovered model reaches the provider router its id implies, which may not be compiled
        // into this build; a worker left with nothing routable is refused.
        let (model_cards, unroutable) = provider_support::partition_routable(config, model_cards);
        for (card, missing) in &unroutable {
            warn!(
                "Dropping model {} discovered from {}: this build carries no {} router; rebuild \
                 with the `{}` Cargo feature to serve it",
                card.id,
                Endpoint::redacted_str(&config.url),
                missing.label,
                missing.feature
            );
        }
        if model_cards.is_empty() {
            let (_, missing) = &unroutable[0];
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("discover_models"),
                message: format!(
                    "every model discovered from {} needs the {} router, which this build does \
                     not carry; rebuild with the `{}` Cargo feature",
                    Endpoint::redacted_str(&config.url),
                    missing.label,
                    missing.feature
                ),
            });
        }
        info!(
            "Discovered {} models from {}: {:?}",
            model_cards.len(),
            Endpoint::redacted_str(&config.url),
            model_cards.iter().map(|c| &c.id).collect::<Vec<_>>()
        );

        context.data.model_cards = model_cards;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/external/discover_models/tests.rs"]
mod tests;
