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
    let (Answer::Alias { card, .. } | Answer::Model(card)) =
        answer(registry, fleet.routing().served_cards(), model_id);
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

/// What a name retrieves, and so the card the list shows it with.
enum Answer<'a> {
    /// An alias of `model`, with its card while a self-hosted worker serves it in the live index.
    Alias {
        model: Arc<str>,
        card: Option<Cow<'a, ModelCard>>,
    },
    /// The name's own card: the published one, else the live index's.
    Model(Option<Cow<'a, ModelCard>>),
}

/// Clone `card` for alias listing under `alias` without copying its `aliases` list.
fn relabel_alias(card: Cow<'_, ModelCard>, alias: String) -> ModelCard {
    match card {
        Cow::Owned(mut card) => {
            card.id = alias;
            card.aliases.clear();
            card
        }
        Cow::Borrowed(card) => {
            let ModelCard {
                id: _,
                display_name,
                aliases: _,
                model_type,
                hf_model_type,
                architectures,
                provider,
                context_length,
                tokenizer_path,
                chat_template,
                reasoning_parser,
                tool_parser,
                metadata,
                id2label,
                num_labels,
            } = card;
            ModelCard {
                id: alias,
                display_name: display_name.clone(),
                aliases: Vec::new(),
                model_type: *model_type,
                hf_model_type: hf_model_type.clone(),
                architectures: architectures.clone(),
                provider: provider.clone(),
                context_length: *context_length,
                tokenizer_path: tokenizer_path.clone(),
                chat_template: chat_template.clone(),
                reasoning_parser: reasoning_parser.clone(),
                tool_parser: tool_parser.clone(),
                metadata: metadata.clone(),
                id2label: id2label.clone(),
                num_labels: *num_labels,
            }
        }
    }
}

/// A batch writes the alias table and the model index before it publishes the fleet, so the
/// published cards and the live tables can disagree. Both endpoints resolve a name here only, so
/// the list shows a name as it retrieves.
fn answer<'a>(registry: &WorkerRegistry, served: &'a ServedCards, name: &str) -> Answer<'a> {
    let mut current = registry.resolve_model_alias(name);
    let mut reloaded: Option<Arc<ModelWorkerSnapshot>> = None;
    loop {
        match current {
            Some(model) => {
                // Reacquire the current fleet after resolving the alias so an alternate holder in
                // an older captured fleet cannot validate a card the current fleet has superseded.
                let latest = registry.global_generation();
                let current_served = latest.routing().served_cards();
                // Honor a live canonical card published for `name` (e.g. between `replace_as`'s
                // fleet publish and its index update) before consulting the former alias target.
                if let Some((published, owner, generation)) =
                    latest.routing().served_card_owner(name)
                {
                    if owner.models_generation() == generation && registry.contains_handle(owner) {
                        let card = if std::ptr::eq(current_served, served) {
                            served.card(name).map(Cow::Borrowed)
                        } else {
                            Some(Cow::Owned(relabel_alias(
                                Cow::Borrowed(published),
                                published.id.clone(),
                            )))
                        };
                        return Answer::Model(card);
                    }
                }
                let generation = registry.model_generation(&model);
                let live = generation.as_ref().map(|generation| generation.routing());
                // The model's published card in the current fleet while an equivalent self-hosted
                // holder still stands in the live index at the same card generation; else the live
                // index's.
                let card = match live {
                    Some(live) if std::ptr::eq(current_served, served) => served
                        .card_with_holder(&model)
                        .filter(|&(_, holder)| live.holds_self_hosted(holder))
                        .map(|(published, _)| Cow::Borrowed(published))
                        .or_else(|| live.self_hosted_card(&model).map(Cow::Owned)),
                    Some(live) => current_served
                        .card_with_holder(&model)
                        .filter(|&(_, holder)| live.holds_self_hosted(holder))
                        .map(|(published, _)| {
                            Cow::Owned(relabel_alias(
                                Cow::Borrowed(published),
                                published.id.clone(),
                            ))
                        })
                        .or_else(|| live.self_hosted_card(&model).map(Cow::Owned)),
                    None => None,
                };
                // Revalidate the alias binding by identity after selecting the card on every path
                // (fast path, live fallback, and retries) so a concurrent replacement that
                // promoted or rebound `name` cannot inherit the new generation of its former
                // target (`add_model_alias` allocates a fresh binding).
                match registry.resolve_model_alias(name) {
                    Some(same) if Arc::ptr_eq(&same, &model) => {
                        return Answer::Alias { model, card };
                    }
                    other => {
                        current = other;
                        reloaded = Some(registry.global_generation());
                    }
                }
            }
            None => {
                let card = match &reloaded {
                    None => served.card(name).map(Cow::Borrowed),
                    Some(fleet) => fleet.routing().served_cards().card(name).map(|published| {
                        Cow::Owned(relabel_alias(
                            Cow::Borrowed(published),
                            published.id.clone(),
                        ))
                    }),
                }
                .or_else(|| {
                    registry
                        .model_generation(name)
                        .and_then(|live| live.routing().self_hosted_card(name))
                        .map(Cow::Owned)
                });
                if card.is_none() {
                    if let Some(model) = registry.resolve_model_alias(name) {
                        current = Some(model);
                        continue;
                    }
                }
                return Answer::Model(card);
            }
        }
    }
}

/// List cards first, then their routable aliases so clients can discover each name they can use.
/// Sort each group by id because registry order varies and cursors must work across replicas.
/// List an alias only under the model it resolves to. This excludes registered ids, losing
/// claims to a contested alias and the reserved wildcard.
/// An alias a batch has registered as a model is listed among the cards, with that model's card,
/// before the batch publishes it, where it stands after. An id the live tables have since made an
/// alias is listed among the aliases.
fn listed_cards(registry: &WorkerRegistry, fleet: &RoutingSnapshot) -> Vec<ModelCard> {
    let served = fleet.served_cards();
    let mut cards = Vec::with_capacity(served.cards().len());
    let mut aliases = Vec::new();
    for published in served.cards() {
        match answer(registry, served, &published.id) {
            Answer::Model(card) => cards.extend(card.map(Cow::into_owned)),
            Answer::Alias {
                card: Some(card), ..
            } => aliases.push(relabel_alias(card, published.id.clone())),
            Answer::Alias { card: None, .. } => {}
        }
    }
    let mut declared = served.aliases().peekable();
    while let Some((first_id, first_alias)) = declared.next() {
        let name = &first_alias.id;
        let resolved = answer(registry, served, name);
        let mut matched = match &resolved {
            Answer::Alias { model, .. } if *first_id == **model => Some(first_alias),
            _ => None,
        };
        while let Some((id, alias)) = declared.next_if(|(_, alias)| alias.id == *name) {
            if let Answer::Alias { model, .. } = &resolved {
                if *id == **model {
                    matched = Some(alias);
                }
            }
        }
        match resolved {
            Answer::Alias {
                card: Some(Cow::Borrowed(_)),
                ..
            } if matched.is_some() => aliases.extend(matched.cloned()),
            Answer::Alias {
                card: Some(card), ..
            } => aliases.push(relabel_alias(card, name.clone())),
            Answer::Model(card) => cards.extend(card.map(Cow::into_owned)),
            Answer::Alias { card: None, .. } => {}
        }
    }
    cards.sort_by(|a, b| a.id.cmp(&b.id));
    cards.dedup_by(|a, b| a.id == b.id);
    aliases.sort_by(|a, b| a.id.cmp(&b.id));
    aliases.dedup_by(|a, b| a.id == b.id);
    cards.extend(aliases);
    cards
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
