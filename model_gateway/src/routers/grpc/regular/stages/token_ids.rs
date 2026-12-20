use std::collections::HashMap;

use llm_tokenizer::traits::Tokenizer;

use crate::routers::common::snapshot::WorkerRegistry;

const VOCAB_SIZE_LABEL: &str = "vocab_size";

/// The smallest size the workers report (an id valid on a larger table is not on a smaller); `None`
/// when no worker reports it.
pub(crate) fn reported_embedding_rows(
    worker_registry: &WorkerRegistry,
    model_id: &str,
) -> Option<usize> {
    worker_registry
        .get_by_model(model_id)
        .iter()
        .filter_map(|worker| {
            worker
                .metadata()
                .spec
                .labels
                .get(VOCAB_SIZE_LABEL)
                .and_then(|rows| rows.parse::<usize>().ok())
        })
        .min()
}

/// The range is a fast path, not a guarantee: a tiktoken encoding leaves holes below it, which only
/// a decode finds.
fn known_to(tokenizer: &dyn Tokenizer, base_vocab: usize, id: u32) -> bool {
    usize::try_from(id).is_ok_and(|id| id < base_vocab) || tokenizer.id_to_token(id).is_some()
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct UnknownTokenId {
    pub(crate) index: usize,
    pub(crate) id: u32,
    pub(crate) bound: String,
}

/// The headless lanes skip the engine front end's checks, so an id past the table must not leave
/// the gateway. The table is padded, so an unknown id passes below the workers' reported size.
pub(crate) fn first_unknown_token_id(
    tokenizer: &dyn Tokenizer,
    ids: &[u32],
    embedding_rows: impl FnOnce() -> Option<usize>,
) -> Option<UnknownTokenId> {
    let base_vocab = tokenizer.vocab_size();
    let known = |id: u32| known_to(tokenizer, base_vocab, id);
    let first_unknown = if base_vocab == 0 {
        0
    } else {
        ids.iter().position(|&id| !known(id))?
    };
    match embedding_rows() {
        Some(rows) => {
            let inside = |id: u32| usize::try_from(id).is_ok_and(|id| id < rows);
            let offset = ids[first_unknown..]
                .iter()
                .position(|&id| !inside(id) && !known(id))?;
            Some(UnknownTokenId {
                index: first_unknown + offset,
                id: ids[first_unknown + offset],
                bound: format!("its embedding table holds {rows} rows"),
            })
        }
        None if base_vocab == 0 => None,
        None => Some(UnknownTokenId {
            index: first_unknown,
            id: ids[first_unknown],
            bound: format!("its vocabulary holds {base_vocab} tokens plus its added tokens"),
        }),
    }
}

pub(crate) fn reject_unknown_token_id(
    tokenizer: &dyn Tokenizer,
    ids: &[u32],
    field: impl std::fmt::Display,
    embedding_rows: impl FnOnce() -> Option<usize>,
) -> Result<(), String> {
    match first_unknown_token_id(tokenizer, ids, embedding_rows) {
        None => Ok(()),
        Some(UnknownTokenId { index, id, bound }) => Err(format!(
            "{field}[{index}] = {id} is not a token of this model: {bound}"
        )),
    }
}

/// Request validation proved the keys non-negative integers.
pub(crate) fn validate_logit_bias_token_ids(
    logit_bias: Option<&HashMap<String, f32>>,
    tokenizer: &dyn Tokenizer,
    embedding_rows: impl FnOnce() -> Option<usize>,
) -> Result<(), String> {
    let Some(bias) = logit_bias.filter(|bias| !bias.is_empty()) else {
        return Ok(());
    };
    let ids: Vec<u32> = bias.keys().filter_map(|key| key.parse().ok()).collect();
    match first_unknown_token_id(tokenizer, &ids, embedding_rows) {
        None => Ok(()),
        Some(UnknownTokenId { id, bound, .. }) => Err(format!(
            "Invalid key in 'logit_bias': '{id}' is not a token of this model: {bound}"
        )),
    }
}

pub(crate) fn validate_stop_token_ids(
    stop_token_ids: Option<&[u32]>,
    tokenizer: &dyn Tokenizer,
    embedding_rows: impl FnOnce() -> Option<usize>,
) -> Result<(), String> {
    let Some(ids) = stop_token_ids.filter(|ids| !ids.is_empty()) else {
        return Ok(());
    };
    match first_unknown_token_id(tokenizer, ids, embedding_rows) {
        None => Ok(()),
        Some(UnknownTokenId { id, bound, .. }) => Err(format!(
            "Invalid id in 'stop_token_ids': '{id}' is not a token of this model: {bound}"
        )),
    }
}

/// Ids known only to the embedding table are dropped: byte-level and HF decoders drop them,
/// tiktoken refuses the whole decode.
pub(crate) fn decodable_ids(tokenizer: &dyn Tokenizer, ids: &[u32]) -> Vec<u32> {
    let base_vocab = tokenizer.vocab_size();
    let known = |id: u32| known_to(tokenizer, base_vocab, id);
    match ids.iter().position(|&id| !known(id)) {
        None => ids.to_vec(),
        Some(first) => {
            let mut kept = Vec::with_capacity(ids.len() - 1);
            kept.extend_from_slice(&ids[..first]);
            kept.extend(ids[first + 1..].iter().copied().filter(|&id| known(id)));
            kept
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/stages/token_ids/tests.rs"]
mod tests;
