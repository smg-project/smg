//! The presence of `anthropic-version` selects Anthropic responses and errors, else OpenAI shapes.
//! Registry models answer from published fleet entries (`ServedModels`) without reading workers.
//! `include_external=true` requires a recognized gateway key and makes no upstream request.

use std::{collections::BTreeMap, sync::Arc};

use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures::future::select_all;
use openai_protocol::{
    messages,
    model_card::ModelCard,
    models::{ListModelsResponse, ModelObject},
    worker::ProviderType,
};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::Value;
use smg_external_router::{known, ExternalRouterSpec};
use smg_worker::{
    identity::{
        basic::{RuntimeType, Worker},
        endpoint::Endpoint,
    },
    registry::{ExternalReadinessScope, PublishedModelAlias},
};
use tracing::{debug, warn};

use crate::{
    app_context::AppContext,
    middleware::{into_messages_envelope, AuthConfig},
    routers::{
        common::{
            header_utils::apply_provider_headers,
            snapshot::{WorkerRegistry, WorkerRegistryExt},
        },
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

    async fn published(
        self,
        list: &ModelList,
        page: &messages::ListModelsQuery,
        request_id: String,
    ) -> Response {
        match self {
            Self::OpenAi => Json(&list.openai).into_response(),
            Self::Anthropic => match list.page(page) {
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

    fn single(self, (openai, anthropic): (&ModelObject, &messages::ModelInfo)) -> Response {
        match self {
            Self::OpenAi => Json(openai).into_response(),
            Self::Anthropic => Json(anthropic).into_response(),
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
        return match &registry.served_models().with_external {
            Some(list) => shape.published(list, &page, request_id).await,
            None => shape.no_models(request_id).await,
        };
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
    let shape = ModelShape::from_headers(headers);
    match registry.served_models().model(model_id) {
        Some(model) => shape.single(model),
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

#[derive(Debug)]
struct ModelList {
    openai: ListModelsResponse,
    anthropic: Vec<messages::ModelInfo>,
    positions: FxHashMap<String, usize>,
}

impl ModelList {
    /// Deduplicates `cards` by id (first wins) so both shapes and cursor positions stay aligned.
    fn of(cards: Vec<ModelCard>) -> Self {
        let mut positions = FxHashMap::with_capacity_and_hasher(cards.len(), Default::default());
        let mut openai = Vec::with_capacity(cards.len());
        let mut anthropic = Vec::with_capacity(cards.len());
        for card in cards {
            if !positions.contains_key(card.id.as_str()) {
                positions.insert(card.id.clone(), anthropic.len());
                Self::push_card(&mut openai, &mut anthropic, card);
            }
        }
        Self::from_parts(openai, anthropic, positions)
    }

    /// `external` must share no id with `listed`: unlike `of`, rows are not deduplicated.
    fn merged(external: BTreeMap<String, ModelCard>, listed: &Self) -> Self {
        let len = external.len() + listed.anthropic.len();
        let mut openai = Vec::with_capacity(len);
        let mut anthropic = Vec::with_capacity(len);
        for card in external.into_values() {
            Self::push_card(&mut openai, &mut anthropic, card);
        }
        if !listed.anthropic.is_empty() {
            openai.extend_from_slice(&listed.openai.data);
            anthropic.extend_from_slice(&listed.anthropic);
            openai.sort_by(|a, b| a.id.cmp(&b.id));
            anthropic.sort_by(|a, b| a.id.cmp(&b.id));
        }
        let positions = anthropic
            .iter()
            .enumerate()
            .map(|(row, model)| (model.id.clone(), row))
            .collect();
        Self::from_parts(openai, anthropic, positions)
    }

    fn push_card(
        openai: &mut Vec<ModelObject>,
        anthropic: &mut Vec<messages::ModelInfo>,
        card: ModelCard,
    ) {
        anthropic.push(messages::ModelInfo::from_model_card(&card));
        openai.push(card.into_model_object());
    }

    fn from_parts(
        openai: Vec<ModelObject>,
        anthropic: Vec<messages::ModelInfo>,
        positions: FxHashMap<String, usize>,
    ) -> Self {
        Self {
            openai: ListModelsResponse {
                object: "list".to_owned(),
                data: openai,
            },
            anthropic,
            positions,
        }
    }

    fn page(
        &self,
        query: &messages::ListModelsQuery,
    ) -> Result<messages::ListModelsResponse, String> {
        messages::ListModelsResponse::page_of_with(&self.anthropic, query, |id| {
            self.positions.get(id).copied()
        })
    }

    /// Both shapes of one model at `row` (the two lists stay aligned by construction).
    fn row(&self, row: usize) -> Option<(&ModelObject, &messages::ModelInfo)> {
        self.openai.data.get(row).zip(self.anthropic.get(row))
    }

    fn rows_of_first(&self, count: usize) -> FxHashMap<String, usize> {
        let rows = self.openai.data.iter().take(count).enumerate();
        rows.map(|(row, model)| (model.id.clone(), row)).collect()
    }
}

/// Published model lists and lookup table for one fleet (`WorkerRegistryExt::served_models`).
#[derive(Debug)]
pub(crate) struct ServedModels {
    listed: ModelList,
    with_external: Option<ModelList>,
    by_name: FxHashMap<String, usize>,
}

impl ServedModels {
    /// Builds self-hosted, alias, and external (`spec.models`) entries in one member pass, copying
    /// only emitted fields. Each group is in id order: registry order varies, and a cursor must
    /// work across replicas. First member wins per id; active `aliases` exclude registered ids,
    /// losing claims, wildcards, and held batch promotions. External cards without a provider take
    /// `provider_of(spec)` (else OpenAI reports `self_hosted`).
    pub(crate) fn of(members: &[Arc<dyn Worker>], aliases: &[PublishedModelAlias]) -> Self {
        let self_hosted = || aliases.iter().filter(|alias| alias.self_hosted);
        let model_of: FxHashMap<&str, &str> = self_hosted()
            .map(|alias| (alias.alias.as_str(), &*alias.canonical_id))
            .collect();
        let (mut models, mut names, mut external) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for worker in members {
            let spec = &worker.metadata().spec;
            if spec.runtime_type == RuntimeType::External {
                // Not `worker.models()`: lazy discovery can swap in one caller's catalogue.
                for card in spec.models.iter() {
                    keep_first(&mut external, &card.id, || {
                        let mut card = listed_card(card, &card.id);
                        if card.provider.is_none() {
                            card.provider = provider_support::provider_of(spec);
                        }
                        card
                    });
                }
                continue;
            }
            worker.any_model(&mut |card| {
                keep_first(&mut models, &card.id, || listed_card(card, &card.id));
                for alias in &card.aliases {
                    if model_of.get(alias.as_str()) == Some(&card.id.as_str()) {
                        keep_first(&mut names, alias, || listed_card(card, alias));
                    }
                }
                false
            });
        }
        names.retain(|name, _| !models.contains_key(name));
        external.retain(|id, _| !models.contains_key(id) && !names.contains_key(id));
        let own_ids = models.len();
        let listed = ModelList::of(models.into_values().chain(names.into_values()).collect());
        let with_external = (!members.is_empty()).then(|| ModelList::merged(external, &listed));
        let mut by_name = listed.rows_of_first(own_ids);
        // An alias answers its model's row, and none where no card of that model stands.
        let aliased: Vec<_> = self_hosted()
            .map(|alias| (&alias.alias, by_name.get(&*alias.canonical_id).copied()))
            .collect();
        for (alias, row) in aliased {
            match row {
                Some(row) => by_name.insert(alias.clone(), row),
                None => by_name.remove(alias),
            };
        }
        Self {
            listed,
            with_external,
            by_name,
        }
    }

    fn model(&self, name: &str) -> Option<(&ModelObject, &messages::ModelInfo)> {
        self.listed.row(*self.by_name.get(name)?)
    }
}

/// The fields of `card` the published entries emit, under `id`.
fn listed_card(card: &ModelCard, id: &str) -> ModelCard {
    ModelCard {
        display_name: card.display_name.clone(),
        provider: card.provider.clone(),
        context_length: card.context_length,
        ..ModelCard::new(id)
    }
}

/// The first card under `id` stays. A lookup allocates no key, as `entry` would.
fn keep_first(cards: &mut BTreeMap<String, ModelCard>, id: &str, card: impl FnOnce() -> ModelCard) {
    if !cards.contains_key(id) {
        cards.insert(id.to_owned(), card());
    }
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
    let served = registry.served_models();
    if served.listed.anthropic.is_empty() {
        shape.no_models(request_id).await
    } else {
        shape.published(&served.listed, page, request_id).await
    }
}

/// Restrict to providers the caller's `router` accepts.
async fn fetch_upstream_models(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    bearer_token: &str,
    router: ExternalRouterSpec,
    page: Option<&messages::ListModelsQuery>,
) -> Option<UpstreamModels> {
    let custom = router.may_take_custom_provider();
    let scope = ExternalReadinessScope::new(None, None, false, |p| router.takes(p), custom)
        .by_registered_provider();
    let mut auth = None;
    let mut pending = Vec::new();
    for urls in registry.healthy_external_urls(scope) {
        if urls.is_empty() {
            continue;
        }
        if auth.is_none() {
            auth = match HeaderValue::from_str(&format!("Bearer {bearer_token}")) {
                Ok(v) => Some(v),
                Err(e) => {
                    warn!("Bearer token contains invalid header characters: {e}");
                    return None;
                }
            };
        }
        pending.extend(urls.iter().map(|url| {
            Box::pin(fetch_models_from(
                client.clone(),
                Arc::clone(url),
                auth.clone(),
                page.cloned(),
            ))
        }));
    }

    if pending.is_empty() {
        return None;
    }

    debug!("Trying {} upstream(s) for model discovery", pending.len());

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
    base_url: Arc<str>,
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
