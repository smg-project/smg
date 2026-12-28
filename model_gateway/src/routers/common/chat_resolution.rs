//! Gateway-level chat model and alias resolution ahead of profile normalization and validation.

use std::sync::Arc;

use axum::{http::Extensions, response::Response};
use openai_protocol::{
    profile::ProviderProfile,
    validated::{parameter_rejection, ChatIngressResolver, ChatModelResolution},
    UNKNOWN_MODEL_ID,
};
use smg_external_router::tenant::TenantRequestMeta;

use crate::{
    app_context::AppContext,
    routers::{
        common::{
            lora, placement,
            snapshot::{RoutingPool, WorkerRegistry},
        },
        inference_pool::{pool_unavailable, InferencePoolScope},
    },
};

/// Alias resolution fixed at ingress so downstream routing cannot switch models mid-flight.
#[derive(Clone, Debug)]
pub(crate) struct IngressResolvedModel {
    pub(crate) requested: String,
    pub(crate) canonical: Option<Arc<str>>,
    pub(crate) direct_served: bool,
}

impl IngressResolvedModel {
    pub(crate) fn for_model<'a>(
        tenant_meta: &'a TenantRequestMeta,
        model_id: &str,
    ) -> Option<&'a Self> {
        tenant_meta
            .extension::<Self>()
            .filter(|resolved| resolved.requested == model_id)
    }
}

#[cfg(feature = "gateway-api")]
fn scope_arc(extensions: &Extensions) -> Option<Arc<InferencePoolScope>> {
    if let Some(scope) = extensions.get::<Arc<InferencePoolScope>>() {
        return Some(Arc::clone(scope));
    }
    extensions
        .get::<TenantRequestMeta>()
        .and_then(|meta| meta.extension::<Arc<InferencePoolScope>>())
        .cloned()
}

#[cfg(not(feature = "gateway-api"))]
fn scope_arc(_extensions: &Extensions) -> Option<Arc<InferencePoolScope>> {
    None
}

fn missing_model_response(message: impl Into<String>) -> Response {
    parameter_rejection("missing_required_parameter", "model", message)
}

/// Resolves an omitted or blank chat `model` to the sole served model in scope.
pub(crate) fn sole_model_for_chat(
    registry: &WorkerRegistry,
    scope: Option<&InferencePoolScope>,
) -> Result<String, Response> {
    let mut sole: Option<String> = None;
    let mut take = |model: &str| {
        model == UNKNOWN_MODEL_ID || sole.get_or_insert_with(|| model.to_string()) == model
    };
    let mut indexed_none = false;
    let at_most_one = match scope {
        None => {
            registry.indexed_model_count() <= 2 && {
                let models = registry.get_models();
                indexed_none = models.is_empty();
                models.iter().all(|model| take(model))
            }
        }
        Some(scope) => {
            let fleet = registry.global_generation();
            let counts = fleet.routing().inference_pool(scope.key());
            sole = counts.and_then(|pool| pool.sole_model()).map(str::to_owned);
            counts.is_none_or(|pool| !pool.multiple_models())
        }
    };
    match (at_most_one, sole, scope) {
        (true, Some(model), _) => Ok(model),
        (true, None, Some(scope)) => Err(pool_unavailable(format!(
            "InferencePool {scope} has no worker that names a model"
        ))),
        (true, None, None) if indexed_none => Err(placement::report_refusal(
            registry,
            placement::RefusalSite {
                function: "v1_chat_completions",
                mode: "Regular",
                pools: &[
                    ("http", RoutingPool::HttpRegular),
                    ("grpc", RoutingPool::GrpcPipelineRegular),
                ],
                canonical: false,
            },
            None,
            UNKNOWN_MODEL_ID,
            placement::no_available_workers("No workers are available"),
        )),
        (_, _, Some(scope)) => Err(missing_model_response(format!(
            "Missing required parameter 'model': InferencePool {scope} serves multiple models"
        ))),
        _ => Err(missing_model_response(
            "Missing required parameter 'model': requests must include 'model' unless the \
             gateway serves exactly one model",
        )),
    }
}

#[derive(Clone)]
pub(crate) struct GatewayChatResolver {
    registry: Arc<WorkerRegistry>,
    scope: Option<Arc<InferencePoolScope>>,
    enable_igw: bool,
}

impl GatewayChatResolver {
    pub(crate) fn from_request(context: &AppContext, extensions: &Extensions) -> Self {
        Self {
            registry: Arc::clone(&context.worker_registry),
            scope: scope_arc(extensions),
            enable_igw: context.router_config.enable_igw,
        }
    }

    fn in_scope(&self, target: &str) -> bool {
        self.scope.as_deref().is_none_or(|scope| {
            self.registry
                .model_generation(target)
                .is_some_and(|snapshot| snapshot.routing().inference_pool(scope.key()).is_some())
        })
    }
}

impl ChatIngressResolver for GatewayChatResolver {
    #[inline]
    fn needs_model_lookup(&self) -> bool {
        self.registry.has_indexed_aliases() || ProviderProfile::has_registered_aliases()
    }

    fn resolve_empty_model(&self, _omitted: bool) -> Result<String, Response> {
        sole_model_for_chat(&self.registry, self.scope.as_deref())
    }

    fn resolve_model(&self, model: &str) -> ChatModelResolution {
        if let Some(canonical) = self.registry.resolve_model_alias(model) {
            if self.in_scope(&canonical) {
                return ChatModelResolution {
                    canonical: Some(canonical),
                    direct_served: false,
                };
            }
            return ChatModelResolution::default();
        }
        if self.registry.contains_canonical_model(model) && self.in_scope(model) {
            return ChatModelResolution {
                canonical: None,
                direct_served: true,
            };
        }
        if let Some((base, _adapter)) = model.rsplit_once(':') {
            let scope_key = self.scope.as_deref().map(InferencePoolScope::key);
            if !self.registry.contains_model(model)
                && lora::has_sglang_grpc(&self.registry, self.enable_igw, scope_key, base)
            {
                if let Some(canonical) = self.registry.resolve_model_alias(base) {
                    if self.in_scope(&canonical) {
                        return ChatModelResolution {
                            canonical: Some(canonical),
                            direct_served: false,
                        };
                    }
                } else if self.registry.contains_canonical_model(base) && self.in_scope(base) {
                    return ChatModelResolution {
                        canonical: Some(Arc::from(base)),
                        direct_served: false,
                    };
                }
            }
        }
        ChatModelResolution::default()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/chat_resolution/tests.rs"]
mod tests;
