//! On `GET /v1/models` and `GET /v1/models/{id}`, the presence of `anthropic-version` selects
//! Anthropic responses and errors. Without it the gateway uses OpenAI shapes. Only Anthropic
//! lists support paging (`limit`, `after_id`, `before_id`) and `lifecycle` filtering.
//!
//! The registry list includes self-hosted models and their routable aliases. Adding external
//! registration cards with `include_external=true` requires a recognized gateway key. This
//! option makes no upstream request, adds no external aliases and affects only the list.

use std::{borrow::Cow, collections::HashSet, sync::Arc};

use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures::future::select_all;
use openai_protocol::{
    messages, model_card::ModelCard, models::ListModelsResponse, worker::ProviderType,
};
use rustc_hash::FxHashMap;
use serde::Deserialize;
use serde_json::Value;
use smg_external_router::{known, ExternalRouterSpec};
use smg_worker::{
    identity::endpoint::Endpoint,
    registry::{Generation, RoutingSnapshot, ServedCards},
};
use tracing::{debug, warn};

use crate::{
    app_context::AppContext,
    middleware::{into_messages_envelope, AuthConfig},
    routers::{
        common::{
            header_utils::apply_provider_headers,
            snapshot::{ModelWorkerSnapshot, WorkerRegistry},
        },
        error,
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

    fn single(self, card: ModelCard) -> Response {
        match self {
            Self::OpenAi => Json(card.into_model_object()).into_response(),
            Self::Anthropic => Json(messages::ModelInfo::from_model_card(&card)).into_response(),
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
        // The members and the cards come from one published fleet.
        let fleet = registry.global_generation();
        if fleet.routing().members().is_empty() {
            return shape.no_models(request_id).await;
        }
        return shape
            .list(
                registered_inventory_cards(registry, fleet.routing()),
                &page,
                request_id,
            )
            .await;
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
    let fleet = registry.global_generation();
    let served = fleet.routing().served_cards();
    let (_, card) = read_as_answered(registry, model_id, |answered| match answered {
        Answer::Alias(model) => registry
            .model_generation(model)
            .and_then(|live| alias_card(live.routing(), served, model)),
        Answer::Model => model_card(registry, served, model_id),
    });
    let shape = ModelShape::from_headers(headers);
    match card {
        Some(card) => shape.single(card.into_owned()),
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

/// The external cards are the registration cards, as lazy discovery can replace
/// `worker.models()` with one caller's catalogue. A card naming no provider carries its
/// worker's: the spec's, then the URL's, as in admission. External endpoint registration omits
/// the spec provider even if declared, leaving only the URL. Local cards and aliases win id
/// collisions. If neither card nor worker identifies a provider, OpenAI reports `self_hosted`.
fn registered_inventory_cards(
    registry: &WorkerRegistry,
    fleet: &RoutingSnapshot,
) -> Vec<ModelCard> {
    let mut cards = listed_cards(registry, fleet);
    cards.extend_from_slice(fleet.served_cards().external());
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

/// What a name is in the live tables, which decides the card it retrieves and the group the list
/// shows it in.
#[derive(Debug, Eq, PartialEq)]
enum Answer {
    /// An alias of this model, which answers with [`alias_card`].
    Alias(Arc<str>),
    /// A model's own id, which answers with [`model_card`].
    Model,
}

/// A batch writes the alias table and the model index before it publishes the fleet, so the
/// published cards and the live tables can disagree. Both endpoints resolve a name here only, so
/// the list shows a name as it retrieves.
fn answer(registry: &WorkerRegistry, name: &str) -> Answer {
    match registry.resolve_model_alias(name) {
        Some(model) => Answer::Alias(model),
        None => Answer::Model,
    }
}

/// Read `name`'s card with `card` under the name's answer, and keep it only while the name still
/// answers so: a batch can change both between the two reads, and a card read under a stale answer
/// is one the name never retrieved.
fn read_as_answered<T>(
    registry: &WorkerRegistry,
    name: &str,
    mut card: impl FnMut(&Answer) -> T,
) -> (Answer, T) {
    let mut answered = answer(registry, name);
    loop {
        let read = card(&answered);
        let now = answer(registry, name);
        if now == answered {
            return (answered, read);
        }
        answered = now;
    }
}

/// The card a model's own id answers with: the published one, else the live index's.
fn model_card<'a>(
    registry: &WorkerRegistry,
    served: &'a ServedCards,
    name: &str,
) -> Option<Cow<'a, ModelCard>> {
    served.card(name).map(Cow::Borrowed).or_else(|| {
        registry
            .model_generation(name)?
            .routing()
            .self_hosted_card(name)
            .map(Cow::Owned)
    })
}

/// The card an alias of `model` answers with while a self-hosted worker of `live`, the model's
/// live generation, serves it: the model's published card while such a worker holds it as it is,
/// so the alias answers as the model does; else the live generation's.
fn alias_card<'a>(
    live: &RoutingSnapshot,
    served: &'a ServedCards,
    model: &str,
) -> Option<Cow<'a, ModelCard>> {
    match served.card(model) {
        Some(published) if live.holds_self_hosted(published) => Some(Cow::Borrowed(published)),
        _ => live.self_hosted_card(model).map(Cow::Owned),
    }
}

/// List cards first, then their routable aliases so clients can discover each name they can use.
/// Sort each group by id because registry order varies and cursors must work across replicas.
/// Each name is listed with the card it retrieves, an alias's under its own id. This excludes
/// the reserved wildcard and an alias whose model no self-hosted worker serves.
/// An alias a batch has registered as a model is listed among the cards, with that model's card,
/// before the batch publishes it, where it stands after. An id the live tables have since made an
/// alias is listed among the aliases.
fn listed_cards(registry: &WorkerRegistry, fleet: &RoutingSnapshot) -> Vec<ModelCard> {
    let served = fleet.served_cards();
    let mut cards = Vec::with_capacity(served.cards().len());
    let mut aliases = Vec::new();
    let mut alias_cards = AliasCards::default();
    let ids = served.cards().iter().map(|card| &card.id);
    // An alias several ids declare comes once: its name answers one card whoever declares it.
    let mut last = None;
    let declared = served
        .aliases()
        .map(|(_, alias)| &alias.id)
        .filter(move |&name| last.replace(name) != Some(name));
    for name in ids.chain(declared) {
        let (answered, card) = read_as_answered(registry, name, |answered| match answered {
            Answer::Model => model_card(registry, served, name).map(Cow::into_owned),
            Answer::Alias(model) => {
                alias_cards
                    .card(registry, served, model)
                    .map(|card| ModelCard {
                        id: name.clone(),
                        ..card.clone()
                    })
            }
        });
        match answered {
            Answer::Model => cards.extend(card),
            Answer::Alias(_) => aliases.extend(card),
        }
    }
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    cards.dedup_by(|a, b| a.id == b.id);
    aliases.sort_by(|a, b| a.id.cmp(&b.id));
    aliases.dedup_by(|a, b| a.id == b.id);
    cards.extend(aliases);
    cards
}

/// Each model's alias card without its own aliases, read once for the aliases that name the model
/// while its live generation stands, so each alias is listed with the card it retrieves.
#[derive(Default)]
struct AliasCards(FxHashMap<Arc<str>, AliasCard>);

/// A model's alias card, as read from its live generation `live`.
#[derive(Default)]
struct AliasCard {
    live: Option<Arc<ModelWorkerSnapshot>>,
    card: Option<ModelCard>,
}

impl AliasCards {
    fn card(
        &mut self,
        registry: &WorkerRegistry,
        served: &ServedCards,
        model: &Arc<str>,
    ) -> Option<&ModelCard> {
        let live = registry.model_generation(model);
        let read = self.0.entry(Arc::clone(model)).or_default();
        if read.live.as_ref().map(Arc::as_ptr) != live.as_ref().map(Arc::as_ptr) {
            read.card = live
                .as_ref()
                .and_then(|live| alias_card(live.routing(), served, model))
                .map(|card| ModelCard {
                    aliases: Vec::new(),
                    ..card.into_owned()
                });
            read.live = live;
        }
        read.card.as_ref()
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
    let cards = listed_cards(registry, registry.global_generation().routing());
    if cards.is_empty() {
        shape.no_models(request_id).await
    } else {
        shape.list(cards, page, request_id).await
    }
}

/// Try healthy external upstreams concurrently, restricted to providers the caller's `router`
/// accepts: the one a worker's spec names, else its URL's, as in admission. Pass the requested
/// page for Messages clients and `None` for OpenAI. Return the first successful inventory or
/// `None` if all fail.
async fn fetch_upstream_models(
    registry: &WorkerRegistry,
    client: &reqwest::Client,
    bearer_token: &str,
    router: ExternalRouterSpec,
    page: Option<&messages::ListModelsQuery>,
) -> Option<UpstreamModels> {
    let unique_urls: Vec<_> = registry
        .global_generation()
        .routing()
        .external_reaching(|provider| router.takes(provider))
        .filter(|w| w.is_healthy())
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
