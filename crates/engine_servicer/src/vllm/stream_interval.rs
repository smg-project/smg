//! vLLM's `--stream-interval`, which vLLM applies in the output processor this servicer replaces.

use std::collections::BTreeMap;

use futures::{stream, StreamExt};
use smg_grpc_client::vllm_proto::{
    generate_response::Response, GenerateResponse, GenerateStreamChunk, OutputLogProbs,
};
use tonic::Status;

use crate::BoxStream;

/// Sends a choice's first tokens at once, later ones once `interval` of them have gathered, and
/// the rest ahead of what ends the choice. It has no timer: as in vLLM, held tokens wait for the
/// engine's next output.
pub(super) fn gather(
    responses: BoxStream<GenerateResponse>,
    interval: usize,
) -> BoxStream<GenerateResponse> {
    if interval <= 1 {
        return responses;
    }
    // By choice index; an entry means the choice's first tokens have gone out.
    let mut held = BTreeMap::new();
    Box::pin(responses.flat_map(move |item| stream::iter(released(&mut held, interval, item))))
}

fn released(
    held: &mut BTreeMap<u32, GenerateStreamChunk>,
    interval: usize,
    item: Result<GenerateResponse, Status>,
) -> Vec<Result<GenerateResponse, Status>> {
    let piece = |chunk| {
        Ok(GenerateResponse {
            response: Some(Response::Chunk(chunk)),
        })
    };
    let ended = match item {
        Ok(GenerateResponse {
            response: Some(Response::Chunk(chunk)),
        }) => {
            let Some(gathered) = held.get_mut(&chunk.index) else {
                if !chunk.token_ids.is_empty() {
                    held.insert(chunk.index, GenerateStreamChunk::default());
                }
                return vec![piece(chunk)];
            };
            append(gathered, chunk);
            if gathered.token_ids.len() < interval {
                return Vec::new();
            }
            return vec![piece(std::mem::take(gathered))];
        }
        Ok(GenerateResponse {
            response: Some(Response::Complete(ref complete)),
        }) => Some(complete.index),
        // An error ends every choice.
        _ => None,
    };
    held.extract_if(.., |index, _| ended.is_none_or(|ended| ended == *index))
        .filter(|(_, chunk)| !chunk.token_ids.is_empty())
        .map(|(_, chunk)| piece(chunk))
        .chain([item])
        .collect()
}

/// Matched with no rest pattern, so a field added to the message is a compile error here.
fn append(held: &mut GenerateStreamChunk, newer: GenerateStreamChunk) {
    let GenerateStreamChunk {
        token_ids,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        output_logprobs,
        input_logprobs,
        index,
    } = newer;
    held.token_ids.extend(token_ids);
    held.prompt_tokens = prompt_tokens;
    held.completion_tokens = completion_tokens;
    held.cached_tokens = cached_tokens;
    if let Some(OutputLogProbs {
        token_logprobs,
        token_ids,
        top_logprobs,
    }) = output_logprobs
    {
        let held = held.output_logprobs.get_or_insert_default();
        held.token_logprobs.extend(token_logprobs);
        held.token_ids.extend(token_ids);
        held.top_logprobs.extend(top_logprobs);
    }
    held.input_logprobs = held.input_logprobs.take().or(input_logprobs);
    held.index = index;
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/stream_interval/tests.rs"]
mod tests;
