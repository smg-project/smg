//! The presence of `anthropic-version` selects Anthropic responses and errors, else OpenAI shapes.
//! `include_external=true` requires a recognized gateway key and makes no upstream request.

use std::collections::HashSet;

use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures::future::select_all;
use openai_protocol::{
    messages, model_card::ModelCard, models::ListModelsResponse, worker::ProviderType,
};
use serde::Deserialize;
use serde_json::Value;
use smg_external_router::{known, ExternalRouterSpec};
use smg_worker::identity::{basic::RuntimeType, endpoint::Endpoint};
use tracing::{debug, warn};

use crate::{
    app_context::AppContext,
    middleware::{into_messages_envelope, AuthConfig},
    routers::{
        common::{header_utils::apply_provider_headers, snapshot::WorkerRegistry},
        error, provider_support,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelShape {
    OpenAi,
    Anthropic,
}

impl ModelShape {
    fn from_headers(headers: &HeaderMap) -> Self {
        if headers.contains_key("anthropic-version") {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }

    /// Match credential scope: a provider key sent with Messages headers may reach only Anthropic
    /// providers, with OpenAI headers only OpenAI-compatible ones.
    fn router(self) -> ExternalRouterSpec {
        match self {
            Self::OpenAi => known::OPENAI,
            Self::Anthropic => known::ANTHROPIC,
        }
    }

    async fn list(
        self,
        cards: Vec<ModelCard>,
        page: &messages::ListModelsQuery,
        request_id: String,
    ) -> Response {
        match self {
            Self::OpenAi => Json(ListModelsResponse::from_model_cards(cards)).into_response(),
            Self::Anthropic => match messages::ListModelsResponse::from_model_cards(cards, page) {
                Ok(list) => Json(list).into_response(),
                Err(why) => {
                    self.error(
                        error::bad_request("invalid_query_parameter", why),
                        request_id,
                    )
                    .await
                }
            },
        }
    }

    fn single(self, card: ModelCard) -> Response {
        match self {
            Self::OpenAi => Json(card.into_model_object()).into_response(),
            Self::Anthropic => Json(messages::ModelInfo::from_model_card(&card)).into_response(),
        }
    }

    async fn not_found(self, model_id: &str, request_id: String) -> Response {
        self.error(error::model_not_found(model_id), request_id)
            .await
    }

    async fn no_models(self, request_id: String) -> Response {
        self.error(
            error::service_unavailable("no_models_available", "No models available"),
            request_id,
        )
        .await
    }

    async fn error(self, response: Response, request_id: String) -> Response {
        match self {
            Self::OpenAi => response,
            Self::Anthropic => into_messages_envelope(response, request_id).await,
        }
    }
}

/// The model list in the shape the caller's headers ask for, from the registry or, for a caller's
/// own bearer token, from the upstream provider.
pub async fn list_models(
    context: &AppContext,
    headers: &HeaderMap,
    query: Option<&str>,
    request_id: String,
) -> Response {
    let client = context.current_client();
    list_models_with(
        &context.worker_registry,
        &client,
        &context.gateway_auth,
        headers,
        query,
        request_id,
    )
    .await
}

pub(crate) async fn list_models_with(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    gateway_auth: &AuthConfig,
    headers: &HeaderMap,
    query: Option<&str>,
    request_id: String,
) -> Response {
    let bearer_token = bearer_token(headers);
    let shape = ModelShape::from_headers(headers);
    let page = match shape {
        ModelShape::Anthropic => match messages::ListModelsQuery::parse(query) {
            Ok(page) => page,
            Err(why) => {
                return shape
                    .error(
                        error::bad_request("invalid_query_parameter", why),
                        request_id,
                    )
                    .await
            }
        },
        ModelShape::OpenAi => messages::ListModelsQuery::default(),
    };

    let include_external = match external_inventory_requested(query) {
        Ok(include) => include,
        Err(why) => {
            return shape
                .error(
                    error::bad_request("invalid_query_parameter", why),
                    request_id,
                )
                .await;
        }
    };
    if include_external {
        if !bearer_token
            .as_deref()
            .is_some_and(|token| gateway_auth.contains_token(token))
        {
            return shape
                .error(
                    error::create_error(
                        StatusCode::FORBIDDEN,
                        "external_inventory_requires_gateway_key",
                        "External inventory requires a configured gateway credential",
                    ),
                    request_id,
                )
                .await;
        }
        if registry.is_empty() {
            return shape.no_models(request_id).await;
        }
        return shape
            .list(registered_inventory_cards(registry), &page, request_id)
            .await;
    }

    // Keep gateway keys, including tenant keys, out of upstream requests.
    if let Some(ref token) = bearer_token {
        if gateway_auth.contains_token(token) {
            return registry_models_response(registry, shape, &page, request_id).await;
        }
    }

    if let Some(ref token) = bearer_token {
        let asked = match shape {
            ModelShape::Anthropic => Some(&page),
            ModelShape::OpenAi => None,
        };
        match fetch_upstream_models(registry, client, token, shape.router(), asked).await {
            Some(UpstreamModels::Page(list)) => return Json(list).into_response(),
            Some(UpstreamModels::Cards(cards)) => {
                return shape.list(cards, &page, request_id).await
            }
            None => {}
        }
    }

    registry_models_response(registry, shape, &page, request_id).await
}

/// Look up a self-hosted model by id or alias.
pub async fn retrieve_model(
    context: &AppContext,
    headers: &HeaderMap,
    model_id: &str,
    request_id: String,
) -> Response {
    retrieve_model_with(&context.worker_registry, headers, model_id, request_id).await
}

/// A canonical id takes precedence over another card's alias, as on other routes.
pub(crate) async fn retrieve_model_with(
    registry: &WorkerRegistry,
    headers: &HeaderMap,
    model_id: &str,
    request_id: String,
) -> Response {
    let canonical = registry.resolve_self_hosted_model_alias(model_id);
    let wanted = canonical.as_deref().unwrap_or(model_id);
    let card = self_hosted_card(registry, wanted);
    let shape = ModelShape::from_headers(headers);
    match card {
        Some(card) => shape.single(card),
        None => shape.not_found(model_id, request_id).await,
    }
}

fn external_inventory_requested(query: Option<&str>) -> Result<bool, String> {
    let mut include = None;
    for (key, value) in url::form_urlencoded::parse(query.unwrap_or("").as_bytes()) {
        if key != "include_external" {
            continue;
        }
        if include.is_some() {
            return Err("include_external: specify the parameter only once".to_owned());
        }
        include = Some(match value.as_ref() {
            "true" => true,
            "false" => false,
            _ => return Err("include_external: expected true or false".to_owned()),
        });
    }
    Ok(include.unwrap_or(false))
}

/// Use `spec.models` because lazy discovery can replace `worker.models()` with one caller's
/// catalogue. Local cards and aliases win id collisions. Fill only missing providers on copies.
/// As in admission, `provider_of` uses the worker spec's provider, then its URL. External
/// endpoint registration omits the spec provider even if declared, leaving only the URL.
/// If neither card nor worker identifies a provider, OpenAI reports `self_hosted`.
fn registered_inventory_cards(registry: &WorkerRegistry) -> Vec<ModelCard> {
    let mut cards = listed_cards(registry);
    for worker in registry.get_all() {
        if worker.metadata().spec.runtime_type == RuntimeType::External {
            let spec = &worker.metadata().spec;
            let provider = provider_support::provider_of(spec);
            cards.extend(spec.models.iter().cloned().map(|mut card| {
                if card.provider.is_none() {
                    card.provider.clone_from(&provider);
                }
                card
            }));
        }
    }
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    cards.dedup_by(|a, b| a.id == b.id);
    cards
}

/// Accept `Bearer` case-insensitively per RFC 7235, falling back to Anthropic's `x-api-key`.
fn bearer_token(headers: &HeaderMap) -> Option<String> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| {
            let (scheme, token) = h.split_at_checked(7)?;
            scheme
                .eq_ignore_ascii_case("bearer ")
                .then(|| token.to_string())
        })
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|h| h.to_str().ok())
                .map(String::from)
        })
}

fn self_hosted_card(registry: &WorkerRegistry, wanted: &str) -> Option<ModelCard> {
    let mut card = None;
    for worker in &registry.get_all() {
        if matches!(worker.metadata().spec.runtime_type, RuntimeType::External) {
            continue;
        }
        let found = worker.any_model(&mut |candidate| {
            let hit = candidate.id == wanted;
            if hit {
                card = Some(candidate.clone());
            }
            hit
        });
        if found {
            break;
        }
    }
    card
}

fn self_hosted_cards(registry: &WorkerRegistry) -> Vec<ModelCard> {
    registry
        .get_all()
        .iter()
        .filter(|w| !matches!(w.metadata().spec.runtime_type, RuntimeType::External))
        .flat_map(|w| w.models())
        .collect()
}

/// Sort each group by id because registry order varies and cursors must work across replicas. List
/// an alias only under the model `resolve_self_hosted_model_alias` gives for it.
fn listed_cards(registry: &WorkerRegistry) -> Vec<ModelCard> {
    let mut cards = self_hosted_cards(registry);
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    let mut aliased: Vec<ModelCard> = cards
        .iter()
        .flat_map(|card| {
            card.aliases
                .iter()
                .filter(|alias| {
                    registry.resolve_self_hosted_model_alias(alias).as_deref()
                        == Some(card.id.as_str())
                })
                .map(|alias| ModelCard {
                    id: alias.clone(),
                    aliases: Vec::new(),
                    ..card.clone()
                })
        })
        .collect();
    aliased.sort_by(|a, b| a.id.cmp(&b.id));
    cards.extend(aliased);
    cards
}

enum UpstreamModels {
    Page(messages::ListModelsResponse),
    Cards(Vec<ModelCard>),
}

async fn registry_models_response(
    registry: &WorkerRegistry,
    shape: ModelShape,
    page: &messages::ListModelsQuery,
    request_id: String,
) -> Response {
    let cards = listed_cards(registry);
    if cards.is_empty() {
        shape.no_models(request_id).await
    } else {
        shape.list(cards, page, request_id).await
    }
}

/// Restrict to providers the caller's `router` accepts, using `provider_of` as in admission.
async fn fetch_upstream_models(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    bearer_token: &str,
    router: ExternalRouterSpec,
    page: Option<&messages::ListModelsQuery>,
) -> Option<UpstreamModels> {
    let unique_urls: Vec<_> = registry
        .get_workers_filtered(None, None, None, Some(RuntimeType::External), true)
        .iter()
        .filter(|w| router.takes(provider_support::provider_of(&w.metadata().spec).as_ref()))
        .map(|w| w.url().to_string())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();

    if unique_urls.is_empty() {
        return None;
    }

    debug!(
        "Trying {} upstream(s) for model discovery",
        unique_urls.len()
    );

    let auth = match HeaderValue::from_str(&format!("Bearer {bearer_token}")) {
        Ok(v) => Some(v),
        Err(e) => {
            warn!("Bearer token contains invalid header characters: {e}");
            return None;
        }
    };

    let mut pending: Vec<_> = unique_urls
        .into_iter()
        .map(|url| {
            Box::pin(fetch_models_from(
                client.clone(),
                url,
                auth.clone(),
                page.cloned(),
            ))
        })
        .collect();

    while !pending.is_empty() {
        let (models, _index, remaining) = select_all(pending).await;
        if models.is_some() {
            return models;
        }
        pending = remaining;
    }

    None
}

async fn fetch_models_from(
    client: reqwest::Client,
    base_url: String,
    auth: Option<HeaderValue>,
    page: Option<messages::ListModelsQuery>,
) -> Option<UpstreamModels> {
    let url = format!("{base_url}/v1/models");
    let asked = match page
        .as_ref()
        .map(messages::ListModelsQuery::to_query_string)
    {
        Some(query) if !query.is_empty() => format!("{url}?{query}"),
        _ => url.clone(),
    };
    // The address as the lines below write it: a userinfo in it masked.
    let shown = Endpoint::redacted_str(&url);
    let req = apply_provider_headers(client.get(&asked), &url, auth.as_ref());

    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            debug!("Failed to reach upstream {shown}: {}", e.without_url());
            return None;
        }
    };

    if !resp.status().is_success() {
        debug!(
            "Upstream {shown} returned {} for model discovery",
            resp.status()
        );
        return None;
    }

    match resp.json::<Value>().await {
        Ok(json) => upstream_models(&json, ProviderType::from_url(&url), page.as_ref()),
        Err(e) => {
            warn!(
                "Failed to parse upstream models from {shown}: {}",
                e.without_url()
            );
            None
        }
    }
}

/// A page that fails to deserialize is an upstream failure and is never paged again. Accept an
/// empty page only for a cursor or `lifecycle` filter, never for `limit` alone.
fn upstream_models(
    json: &Value,
    provider: Option<ProviderType>,
    page: Option<&messages::ListModelsQuery>,
) -> Option<UpstreamModels> {
    if let Some(query) = page {
        if json.get("has_more").is_some_and(Value::is_boolean) {
            return match messages::ListModelsResponse::deserialize(json) {
                Ok(list) if !list.data.is_empty() || query.narrows() => {
                    Some(UpstreamModels::Page(list))
                }
                Ok(_) => None,
                Err(e) => {
                    debug!("Upstream page is not in the Messages shape: {e}");
                    None
                }
            };
        }
    }
    let mut cards = ListModelsResponse::parse_upstream(json, provider);
    if page.is_some() {
        // A cursor names the same position whichever upstream answered.
        cards.sort_by(|a, b| a.id.cmp(&b.id));
    }
    (!cards.is_empty()).then_some(UpstreamModels::Cards(cards))
}

#[cfg(test)]
#[path = "../../tests/unit/endpoints/models/tests.rs"]
mod tests;
