//! Common test utilities of the wire crate's integration tests: the counting
//! allocator, and the frames and add-requests the allocation pins allocate
//! over and the counted modes count.
#![allow(dead_code)] // each integration test binary uses a subset of these helpers

pub mod counting_alloc;

use bytes::Bytes;
use engine_zmq_client::{
    codec::encode_msgpack,
    protocol::{
        sglang::{
            output::BatchTokenIDSlimOutput,
            request::{SglangRequest, TokenizedGenerateReqInput as SglangGenerate},
        },
        tokenspeed::{
            output::BatchTokenIDOutSlim, request::TokenizedGenerateReqInput as TokenSpeedGenerate,
        },
        trtllm::request::TrtllmGenerateReqInput,
        vllm::{
            logprobs::{Logprobs, PositionLogprobs, TokenLogprob},
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
            request::EngineCoreRequest,
        },
    },
};

/// One engine step for one request: one new token with its logprob and five
/// ranked candidates (the sampled token first, as the engine lists them).
pub fn one_token_five_candidates() -> Vec<Bytes> {
    let entries = (0..6)
        .map(|rank| TokenLogprob {
            token_id: 100 + rank,
            logprob: -0.25 * (rank as f32 + 1.0),
            rank: if rank == 0 { 7 } else { rank },
        })
        .collect();
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "req-1".into(),
            new_token_ids: vec![100],
            new_logprobs: Some(Logprobs {
                positions: vec![PositionLogprobs { entries }],
            }),
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }],
        scheduler_stats: None,
        kv_transfer: None,
        cache_hits: None,
        timestamp: 0.0,
        finished_requests: None,
    });
    vec![Bytes::from(encode_msgpack(&outputs).expect("encode"))]
}

/// A request id of the length the gateway mints, numbered.
fn request_id(index: usize) -> String {
    format!("req-0123456789abcdef0123456789abcdef{index:06}")
}

/// One engine step of `outputs` plain outputs (one new token each, no
/// logprobs, none finished) on the vLLM wire.
pub fn plain_step(outputs: usize) -> Vec<Bytes> {
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: (0..outputs)
            .map(|index| EngineCoreOutput {
                request_id: request_id(index).into(),
                new_token_ids: vec![100 + index as u32],
                ..Default::default()
            })
            .collect(),
        scheduler_stats: None,
        kv_transfer: None,
        cache_hits: None,
        timestamp: 0.0,
        finished_requests: None,
    });
    vec![Bytes::from(encode_msgpack(&outputs).expect("encode"))]
}

/// The two slim wires' step of `outputs` outputs (one new token each, no
/// logprobs), every output finished with `reason` when it is not empty: the
/// first wire's batch, then the second's, each as its one frame.
pub fn slim_steps(outputs: usize, reason: &str) -> (Vec<Bytes>, Vec<Bytes>) {
    let reasons: Vec<String> = (0..outputs).map(|_| reason.to_string()).collect();
    let zeros: Vec<u32> = vec![0; outputs];
    let no_logprobs: Vec<Vec<f64>> = vec![Vec::new(); outputs];
    let no_logprob_ids: Vec<Vec<u32>> = vec![Vec::new(); outputs];
    let sglang = BatchTokenIDSlimOutput {
        rids: (0..outputs).map(|index| request_id(index).into()).collect(),
        output_ids: (0..outputs).map(|index| vec![100 + index as u32]).collect(),
        finished_reasons: reasons.clone(),
        finished_messages: vec![None; outputs],
        finished_matched: vec![None; outputs],
        prompt_tokens: zeros.clone(),
        completion_tokens: zeros.clone(),
        cached_tokens: zeros.clone(),
        output_token_logprobs_val: no_logprobs.clone(),
        output_token_logprobs_idx: no_logprob_ids.clone(),
        ..Default::default()
    };
    let tokenspeed = BatchTokenIDOutSlim {
        rids: (0..outputs).map(|index| request_id(index).into()).collect(),
        output_ids: (0..outputs).map(|index| vec![100 + index as u32]).collect(),
        finished_reasons: reasons,
        prompt_tokens: zeros.clone(),
        completion_tokens: zeros.clone(),
        cached_tokens: zeros,
        output_token_logprobs_val: no_logprobs,
        output_token_logprobs_idx: no_logprob_ids,
        ..Default::default()
    };
    (
        vec![Bytes::from(encode_msgpack(&sglang).expect("encode"))],
        vec![Bytes::from(encode_msgpack(&tokenspeed).expect("encode"))],
    )
}

/// The prompt of the add-requests: 8,192 token ids, a long prompt, spread over
/// the id range so the ids take their usual three bytes each.
const PINNED_PROMPT_TOKENS: u32 = 8192;

fn prompt_ids() -> Vec<u32> {
    (0..PINNED_PROMPT_TOKENS)
        .map(|position| 1_000 + (position * 7_919) % 150_000)
        .collect()
}

/// A request id of the length the gateway mints.
const PINNED_REQUEST_ID: &str = "req-0123456789abcdef0123456789abcdef012345";

/// The pinned add-request of each wire: the pinned id and prompt.
pub fn vllm_add() -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: PINNED_REQUEST_ID.to_string(),
        prompt_token_ids: Some(prompt_ids()),
        sampling_params: Some(Default::default()),
        ..Default::default()
    }
}

pub fn tokenspeed_add() -> TokenSpeedGenerate {
    TokenSpeedGenerate {
        rid: PINNED_REQUEST_ID.to_string(),
        input_ids: prompt_ids(),
        ..Default::default()
    }
}

pub fn trtllm_add() -> TrtllmGenerateReqInput {
    TrtllmGenerateReqInput {
        rid: PINNED_REQUEST_ID.to_string(),
        input_ids: prompt_ids(),
        ..Default::default()
    }
}

pub fn sglang_add() -> SglangRequest {
    SglangRequest::Generate(SglangGenerate {
        rid: PINNED_REQUEST_ID.to_string(),
        input_ids: prompt_ids(),
        ..Default::default()
    })
}
