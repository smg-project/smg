//! SGLang's OpenAI `base:adapter` selector, resolved before family routing.
//! Exact registered model names and aliases always take precedence. The
//! request body then carries the base model and the existing LoRA extension
//! through tokenization, cache routing, and the scheduler request builder.

use std::sync::Arc;

use axum::response::Response;

use super::{no_router, route_error, router_ids, Gateway, InferencePoolScope, RouterTrait};
use crate::routers::common::snapshot::RoutingPool;

impl Gateway {
    fn has_sglang_grpc(&self, model: &str, scope: Option<&InferencePoolScope>) -> bool {
        // A selector needs a registered base, even when its name is the wildcard.
        let Some(snapshot) = self.worker_registry.model_generation(model) else {
            return false;
        };
        let routing = snapshot.routing();
        match scope {
            None => routing.has_sglang_grpc(),
            Some(scope) => routing.inference_pool(scope.key()).is_some_and(|pool| {
                if self.enable_igw {
                    pool.sglang_grpc_regular() > 0
                } else {
                    pool.has_sglang_grpc()
                }
            }),
        }
    }

    pub(super) fn normalize_model(
        &self,
        scope: Option<&InferencePoolScope>,
        model: &mut String,
        lora_path: &mut Option<String>,
    ) -> Result<Option<String>, Response> {
        let Some((base, adapter)) = model.rsplit_once(':') else {
            return Ok(None);
        };
        let registry = &self.worker_registry;
        let exact = match scope {
            None => registry.contains_model(model),
            Some(scope) => registry
                .model_generation(model)
                .is_some_and(|snapshot| snapshot.routing().inference_pool(scope.key()).is_some()),
        };
        if exact || !self.has_sglang_grpc(base, scope) {
            return Ok(None);
        }
        if adapter.trim().is_empty() {
            return Err(route_error::bad_request(
                "invalid_lora_adapter",
                "model:adapter requires a non-empty adapter name",
            ));
        }
        if lora_path.as_deref().is_some_and(|path| path != adapter) {
            return Err(route_error::bad_request(
                "conflicting_lora_adapter",
                "model adapter and lora_path must select the same adapter",
            ));
        }
        let base = base.to_string();
        *lora_path = Some(adapter.to_string());
        model.truncate(base.len());
        Ok(Some(base))
    }

    /// Preserve HTTP-only native contracts. When the model has a SGLang
    /// gRPC pool, an explicit adapter must not fall through to a family
    /// that may ignore it, even if that family's router is the default.
    pub(super) fn select_router_for_adapter(
        &self,
        scope: Option<&InferencePoolScope>,
        model: &str,
        adapter: Option<&str>,
        normalized: bool,
    ) -> Result<Arc<dyn RouterTrait>, Response> {
        let lora = normalized || (adapter.is_some() && self.has_sglang_grpc(model, scope));
        if let Some(scope) = scope {
            return self.select_scoped_router(scope, Some(model), lora);
        }
        if lora {
            self.select_lora_router(model)
        } else {
            self.select_router_for_request(Some(model))
        }
        .ok_or_else(no_router)
    }

    /// A normalized adapter must stay on a gRPC router, including under a scope.
    pub(super) fn single_router(&self, lora: bool) -> Option<Arc<dyn RouterTrait>> {
        let default = self.default_router.load();
        let default = default.as_ref()?;
        if lora
            && !matches!(
                default.id,
                router_ids::GRPC_REGULAR | router_ids::GRPC_PD | router_ids::GRPC_EPD
            )
        {
            return None;
        }
        default.router.clone()
    }

    fn select_lora_router(&self, model: &str) -> Option<Arc<dyn RouterTrait>> {
        if !self.enable_igw {
            return self.single_router(true);
        }
        let snapshot = self.worker_registry.generation(model);
        let size = |pool| snapshot.routing().sglang_grpc_count(pool);
        let weights = self.family_weights(size);
        self.pick_router_by_weights(&weights).or_else(|| {
            self.incomplete_disaggregated_router(
                size(RoutingPool::GrpcEncode),
                size(RoutingPool::GrpcPrefill) + size(RoutingPool::GrpcDecode),
                0,
            )
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/gateway/lora/tests.rs"]
mod tests;
