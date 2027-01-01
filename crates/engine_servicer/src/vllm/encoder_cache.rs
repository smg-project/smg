use rustc_hash::FxHashMap;
use serde_json::Value;
use smg_grpc_client::{media_identity, vllm_proto as vllm};
use tonic::Status;

use super::VllmModelInfo;

const CPU_CONNECTOR: &str = "ECCPUConnector";
const MOONCAKE_CONNECTOR: &str = "ECMooncakeConnector";

/// The refusal in the Python servicer's words.
const HANDLES_SHORT: &str = "multimodal payload carries grid tensors but no pixel_values and \
                             ec_transfer_params_json is not usable for every pixel-less media \
                             item; a pixel-less request requires a handoff";

pub(super) fn is_consumer(model: &VllmModelInfo) -> bool {
    matches!(model.ec_role.as_str(), "ec_consumer" | "ec_both")
}

pub(super) fn is_producer(model: &VllmModelInfo) -> bool {
    matches!(model.ec_role.as_str(), "ec_producer" | "ec_both")
}

fn batches(req: &vllm::GenerateRequest) -> impl Iterator<Item = &vllm::MultimodalInputs> {
    req.mm_inputs.iter().chain(req.extra_mm_inputs.iter())
}

fn valid_cpu_handle(handle: Option<&Value>) -> bool {
    let Some(handle) = handle.and_then(Value::as_object) else {
        return false;
    };
    handle
        .get("peer_host")
        .and_then(Value::as_str)
        .is_some_and(|host| !host.is_empty())
        && handle
            .get("peer_port")
            .and_then(Value::as_u64)
            .is_some_and(|port| (1..=65535).contains(&port))
}

fn missing_batches(req: &vllm::GenerateRequest) -> impl Iterator<Item = &vllm::MultimodalInputs> {
    batches(req).filter(|batch| batch.pixel_values.is_none())
}

pub(super) fn check_consumer_handoff(
    req: &vllm::GenerateRequest,
    model: &VllmModelInfo,
    params: &Value,
) -> Result<(), Status> {
    if batches(req).all(|batch| batch.pixel_values.is_some()) {
        return Ok(());
    }
    let named = params.as_object().is_some_and(|object| !object.is_empty());
    if is_consumer(model) && named && handles_cover(req, &model.ec_connector, params) {
        Ok(())
    } else {
        Err(Status::invalid_argument(HANDLES_SHORT))
    }
}

fn handles_cover(req: &vllm::GenerateRequest, connector: &str, params: &Value) -> bool {
    if missing_batches(req).any(|batch| batch.mm_hashes.is_empty())
        && matches!(connector, CPU_CONNECTOR | MOONCAKE_CONNECTOR)
    {
        return false;
    }
    match connector {
        CPU_CONNECTOR => missing_batches(req)
            .flat_map(|batch| batch.mm_hashes.iter())
            .all(|hash| valid_cpu_handle(params.get(hash))),
        MOONCAKE_CONNECTOR => {
            // Mooncake consumes one transfer id per occurrence of a hash.
            let Some(items) = params.get("ec_items").and_then(Value::as_array) else {
                return false;
            };
            let mut counts: FxHashMap<&str, usize> =
                FxHashMap::with_capacity_and_hasher(items.len(), Default::default());
            for item in items {
                let valid_id = item
                    .get("transfer_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !id.is_empty());
                if valid_id {
                    if let Some(hash) = item.get("mm_hash").and_then(Value::as_str) {
                        *counts.entry(hash).or_insert(0) += 1;
                    }
                }
            }
            missing_batches(req)
                .flat_map(|batch| batch.mm_hashes.iter())
                .all(|hash| match counts.get_mut(hash.as_str()) {
                    Some(remaining) if *remaining > 0 => {
                        *remaining -= 1;
                        true
                    }
                    _ => false,
                })
        }
        _ => true,
    }
}

pub(super) fn producer_identity(
    req: &vllm::GenerateRequest,
    model: &VllmModelInfo,
) -> Option<vllm::MediaIdentity> {
    if !is_producer(model) || batches(req).next().is_none() {
        return None;
    }
    if batches(req).any(|batch| batch.pixel_values.is_none() || batch.mm_hashes.is_empty()) {
        return None;
    }
    let prompt_token_ids = match req.input.as_ref() {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) => tokenized.input_ids.clone(),
        _ => return None,
    };
    let mut stripped = batches(req).filter_map(media_identity::identity);
    Some(vllm::MediaIdentity {
        prompt_token_ids,
        mm_inputs: stripped.next(),
        extra_mm_inputs: stripped.collect(),
    })
}

/// A CPU connector may evict an encoding and return metadata without its address, and the prefill
/// side has no pixels to recompute it, so the completion is refused.
pub(super) fn check_producer_handles(
    model: &VllmModelInfo,
    identity: &vllm::MediaIdentity,
    complete: &vllm::GenerateComplete,
) -> Result<(), Status> {
    if model.ec_connector != CPU_CONNECTOR {
        return Ok(());
    }
    let handles: Value = complete
        .ec_transfer_params_json
        .as_deref()
        .and_then(|json| serde_json::from_str(json).ok())
        .unwrap_or(Value::Null);
    let covered = identity
        .mm_inputs
        .iter()
        .chain(identity.extra_mm_inputs.iter())
        .flat_map(|batch| batch.mm_hashes.iter())
        .all(|hash| valid_cpu_handle(handles.get(hash)));
    if covered {
        Ok(())
    } else {
        Err(Status::internal(
            "Encoder returned an incomplete ECCPU transfer handle",
        ))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/encoder_cache/tests.rs"]
mod tests;
