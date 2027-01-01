//! SGLang's OpenAI `base:adapter` selector; exact registered model names and aliases always take
//! precedence.

use axum::response::Response;
use smg_worker::inference_pool::InferencePoolKey;

use crate::routers::{common::snapshot::WorkerRegistry, error};

/// Set only when Chat stripped `:adapter`, never for a client-supplied `lora_path` alone.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NormalizedChatBase;

pub(crate) fn has_sglang_grpc(
    registry: &WorkerRegistry,
    enable_igw: bool,
    pool: Option<&InferencePoolKey>,
    model: &str,
) -> bool {
    // A selector needs a registered base, even when its name is the wildcard.
    let Some(snapshot) = registry.model_generation(model) else {
        return false;
    };
    let routing = snapshot.routing();
    match pool {
        None => routing.has_sglang_grpc(),
        Some(key) => routing.inference_pool(key).is_some_and(|counts| {
            if enable_igw {
                counts.sglang_grpc_regular() > 0
            } else {
                counts.has_sglang_grpc()
            }
        }),
    }
}

pub(crate) fn selector_base<'a>(
    registry: &WorkerRegistry,
    enable_igw: bool,
    pool: Option<&InferencePoolKey>,
    model: &'a str,
) -> Option<(&'a str, &'a str)> {
    let (base, adapter) = model.rsplit_once(':')?;
    let exact = match pool {
        None => registry.contains_model(model),
        Some(key) => registry
            .model_generation(model)
            .is_some_and(|snapshot| snapshot.routing().inference_pool(key).is_some()),
    };
    (!exact && has_sglang_grpc(registry, enable_igw, pool, base)).then_some((base, adapter))
}

pub(crate) fn normalize_model(
    registry: &WorkerRegistry,
    enable_igw: bool,
    pool: Option<&InferencePoolKey>,
    model: &mut String,
    lora_path: &mut Option<String>,
) -> Result<Option<String>, Response> {
    let Some((base, adapter)) = selector_base(registry, enable_igw, pool, model) else {
        return Ok(None);
    };
    if adapter.trim().is_empty() {
        return Err(error::bad_request(
            "invalid_lora_adapter",
            "model:adapter requires a non-empty adapter name",
        ));
    }
    if lora_path.as_deref().is_some_and(|path| path != adapter) {
        return Err(error::bad_request(
            "conflicting_lora_adapter",
            "model adapter and lora_path must select the same adapter",
        ));
    }
    let base = base.to_string();
    *lora_path = Some(adapter.to_string());
    model.truncate(base.len());
    Ok(Some(base))
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/lora/tests.rs"]
pub(crate) mod tests;
