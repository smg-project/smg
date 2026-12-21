use openai_protocol::{
    model_card::ModelCard,
    worker::{ProviderType, RuntimeType, WorkerModels, WorkerSpec},
};
use smg_external_router::{home_among, known, ExternalRouterSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MissingRouter {
    pub label: &'static str,
    pub feature: &'static str,
}

/// The provider a worker spec targets: an explicit `provider`, else a known
/// provider URL. `None` for a self-hosted engine, and for an external
/// endpoint that names no provider, which the OpenAI-compatible router takes
/// as its fallback. The models listing reads a worker's provider here too, so
/// admission and the listing judge a worker alike.
pub(crate) fn provider_of(spec: &WorkerSpec) -> Option<ProviderType> {
    spec.provider
        .clone()
        .or_else(|| ProviderType::from_url(&spec.url))
}

pub(crate) fn targets_provider(spec: &WorkerSpec) -> bool {
    spec.runtime_type == RuntimeType::External || provider_of(spec).is_some()
}

/// Only the listed models are dispatched to a worker that lists any, so the worker's own provider
/// counts alone when it serves every model.
fn providers_needed(spec: &WorkerSpec) -> Vec<Option<ProviderType>> {
    let default = provider_of(spec);
    let cards: &[_] = match &spec.models {
        WorkerModels::Wildcard => &[],
        WorkerModels::Single(card) => std::slice::from_ref(card.as_ref()),
        WorkerModels::Multi(cards) => cards,
    };
    if cards.is_empty() {
        return vec![default];
    }
    let mut needed: Vec<Option<ProviderType>> = cards
        .iter()
        .map(|card| card.provider.clone().or_else(|| default.clone()))
        .collect();
    needed.dedup();
    needed
}

/// `None` when the spec is not a provider target or every router it can reach is compiled in.
pub(crate) fn missing_router_among(
    spec: &WorkerSpec,
    known: &[ExternalRouterSpec],
) -> Option<MissingRouter> {
    if !targets_provider(spec) {
        return None;
    }
    providers_needed(spec).into_iter().find_map(|provider| {
        match home_among(known, provider.as_ref()) {
            Some(router) if router.compiled => None,
            Some(router) => Some(MissingRouter {
                label: router.label,
                feature: router.feature,
            }),
            None => Some(MissingRouter {
                label: "external",
                feature: "providers",
            }),
        }
    })
}

pub(crate) fn partition_routable_among(
    spec: &WorkerSpec,
    cards: Vec<ModelCard>,
    known: &[ExternalRouterSpec],
) -> (Vec<ModelCard>, Vec<(ModelCard, MissingRouter)>) {
    let default = provider_of(spec);
    let mut routable = Vec::with_capacity(cards.len());
    let mut unroutable = Vec::new();
    for card in cards {
        let provider = card.provider.clone().or_else(|| default.clone());
        match home_among(known, provider.as_ref()) {
            Some(router) if router.compiled => routable.push(card),
            Some(router) => unroutable.push((
                card,
                MissingRouter {
                    label: router.label,
                    feature: router.feature,
                },
            )),
            None => unroutable.push((
                card,
                MissingRouter {
                    label: "external",
                    feature: "providers",
                },
            )),
        }
    }
    (routable, unroutable)
}

pub(crate) fn partition_routable(
    spec: &WorkerSpec,
    cards: Vec<ModelCard>,
) -> (Vec<ModelCard>, Vec<(ModelCard, MissingRouter)>) {
    partition_routable_among(spec, cards, &known::all())
}

pub(crate) fn missing_router(spec: &WorkerSpec) -> Option<MissingRouter> {
    missing_router_among(spec, &known::all())
}

#[cfg(test)]
#[path = "../../tests/unit/routers/provider_support/tests.rs"]
mod tests;
