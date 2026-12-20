//! On `GET /v1/models` and `GET /v1/models/{id}`, the presence of `anthropic-version` selects
//! Anthropic responses and errors. Without it the gateway uses OpenAI shapes. Only Anthropic
//! lists support paging (`limit`, `after_id`, `before_id`) and `lifecycle` filtering.
//!
//! The registry list includes self-hosted models and their routable aliases. Adding external
//! registration cards with `include_external=true` requires a recognized gateway key. This
//! option makes no upstream request, adds no external aliases and affects only the list.
//!
//! Both endpoints answer the registry's models from the entries published with the fleet
//! (`ServedModels`): such a request reads no worker.

use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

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
    registry::PublishedModelAlias,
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

    /// Match credential scope on a model refresh after a serving miss. A provider key sent with
    /// Messages headers may reach only Anthropic providers. With OpenAI headers it may reach
    /// only OpenAI-compatible providers.
    fn router(self) -> ExternalRouterSpec {
        match self {
            Self::OpenAi => known::OPENAI,
            Self::Anthropic => known::ANTHROPIC,
        }
    }

    /// Page Anthropic results locally, returning a Messages 400 for an unknown cursor.
    /// OpenAI clients get the whole inventory.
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

    /// As [`Self::list`], of a list published with the fleet: no card is read or copied.
    async fn published(
        self,
        list: &ModelList,
        page: &messages::ListModelsQuery,
        request_id: String,
    ) -> Response {
        match self {
            Self::OpenAi => Json(&list.openai).into_response(),
            Self::Anthropic => match messages::ListModelsResponse::page_of(&list.anthropic, page) {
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

    /// An unknown id gets the standard model 404, mapped to `not_found_error` for Messages.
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

    /// Keep OpenAI errors intact. Messages errors carry a top-level `type` and `request_id`.
    async fn error(self, response: Response, request_id: String) -> Response {
        match self {
            Self::OpenAi => response,
            Self::Anthropic => into_messages_envelope(response, request_id).await,
        }
    }
}

/// Pass the caller's headers and URI query. Messages errors identify the request by `request_id`.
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

    // Try the caller's provider key first. Fall back to the registry if no upstream succeeds.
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

/// Look up a self-hosted model by id or alias. Return a 404 in the caller's error shape
/// for unknown names, with `request_id` for Messages.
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

/// Accept at most one boolean `include_external` (default false). Ignore other fields here.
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

/// One list in each API family's entries: the same names in the same order.
#[derive(Debug)]
struct ModelList {
    openai: ListModelsResponse,
    anthropic: Vec<messages::ModelInfo>,
}

impl ModelList {
    /// The entries of `cards`, one of an id, in the order given.
    fn of(cards: Vec<ModelCard>) -> Self {
        let anthropic = cards
            .iter()
            .map(messages::ModelInfo::from_model_card)
            .collect();
        Self {
            anthropic,
            openai: ListModelsResponse::from_model_cards(cards),
        }
    }
}

/// What the two endpoints answer for one fleet: built as the fleet is published, and read
/// through [`WorkerRegistryExt::served_models`].
#[derive(Debug)]
pub(crate) struct ServedModels {
    /// The self-hosted models, then their aliases.
    listed: ModelList,
    /// The list under `include_external=true`. `None` for a fleet of no worker.
    with_external: Option<ModelList>,
    /// A self-hosted model's row in `listed`, under its id and under each alias of it.
    by_name: FxHashMap<String, usize>,
}

impl ServedModels {
    /// Reads every member's cards once, and copies a card for a listed name, not for a member.
    ///
    /// Cards come first, then their self-hosted aliases, so clients can discover each name
    /// they can use. Each group is in id order: registry order varies, and a cursor must work
    /// across replicas. `aliases` are the registry's active ones, so no registered id, losing
    /// claim, reserved wildcard or promotion an open batch holds back is listed. Where
    /// members' cards of one id differ, the first member's answers.
    ///
    /// An external worker lists `spec.models`: lazy discovery can replace `worker.models()`
    /// with one caller's catalogue. A card that names no provider takes `provider_of`'s, as
    /// admission reads a worker. With none, OpenAI reports `self_hosted`.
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
                for card in spec.models.iter() {
                    keep_first(&mut external, &card.id, || {
                        let mut card = card.clone();
                        if card.provider.is_none() {
                            card.provider = provider_support::provider_of(spec);
                        }
                        card
                    });
                }
                continue;
            }
            worker.any_model(&mut |card| {
                keep_first(&mut models, &card.id, || card.clone());
                for alias in &card.aliases {
                    if model_of.get(alias.as_str()) == Some(&card.id.as_str()) {
                        keep_first(&mut names, alias, || ModelCard {
                            id: alias.clone(),
                            aliases: Vec::new(),
                            ..card.clone()
                        });
                    }
                }
                false
            });
        }
        names.retain(|name, _| !models.contains_key(name));
        external.retain(|id, _| !models.contains_key(id) && !names.contains_key(id));
        let own_ids = models.len();
        let listed = ModelList::of(models.into_values().chain(names.into_values()).collect());
        let with_external = (!members.is_empty()).then(|| {
            let mut all = ModelList::of(external.into_values().collect());
            all.openai.data.extend_from_slice(&listed.openai.data);
            all.anthropic.extend_from_slice(&listed.anthropic);
            all.openai.data.sort_by(|a, b| a.id.cmp(&b.id));
            all.anthropic.sort_by(|a, b| a.id.cmp(&b.id));
            all
        });
        let own = listed.openai.data.iter().take(own_ids).enumerate();
        let mut by_name: FxHashMap<String, usize> =
            own.map(|(row, model)| (model.id.clone(), row)).collect();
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
        let row = *self.by_name.get(name)?;
        let (openai, anthropic) = (&self.listed.openai.data, &self.listed.anthropic);
        openai.get(row).zip(anthropic.get(row))
    }
}

/// The first card under `id` stays. A lookup allocates no key, as `entry` would.
fn keep_first(cards: &mut BTreeMap<String, ModelCard>, id: &str, card: impl FnOnce() -> ModelCard) {
    if !cards.contains_key(id) {
        cards.insert(id.to_owned(), card());
    }
}

/// Relay Anthropic pages with their lifecycle, token limits and page markers intact.
/// OpenAI lists supply the full inventory for local paging when requested.
enum UpstreamModels {
    Page(messages::ListModelsResponse),
    Cards(Vec<ModelCard>),
}

/// Return 503 for an empty self-hosted inventory, before applying the requested page.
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

/// Try healthy external upstreams concurrently, restricted to providers the caller's `router`
/// accepts. Use `provider_of` as in admission. Pass the requested page for Messages clients
/// and `None` for OpenAI. Return the first successful inventory or `None` if all fail.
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

/// For a Messages client, a boolean `has_more` marks a page. A page that fails to deserialize
/// is an upstream failure. Never page it again. Accept an empty page only for a cursor or
/// `lifecycle` filter, never for `limit` alone.
/// For other bodies or OpenAI clients, read `data[].id` as the full inventory or return
/// `None` if there are no usable ids.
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
