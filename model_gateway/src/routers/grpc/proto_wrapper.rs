//! Unified enums over each supported gRPC backend's proto types, so the router works with any
//! backend.

use std::{
    borrow::Cow,
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use futures::future::select_all;
use futures_util::StreamExt;
use smg_grpc_client::{
    abort_on_drop::DEFERRED_ABORT_MAX_WAIT,
    mlx_engine::AbortOnDropStream as MlxStream,
    mlx_proto::{self as mlx},
    sglang_proto::{self as sglang, generate_complete::MatchedStop as SglangMatchedStop},
    sglang_scheduler::AbortOnDropStream as SglangStream,
    tokenspeed_proto::{
        self as tokenspeed, generate_complete::MatchedStop as TokenSpeedMatchedStop,
    },
    tokenspeed_scheduler::AbortOnDropStream as TokenSpeedStream,
    trtllm_proto::{self as trtllm, generate_complete::MatchedStop as TrtllmMatchedStop},
    trtllm_service::AbortOnDropStream as TrtllmStream,
    vllm_engine::AbortOnDropStream as VllmStream,
    vllm_proto::{self as vllm, generate_complete::MatchedStop as VllmMatchedStop},
    RequestDeadline,
};
use smg_worker::{
    health::liveness,
    identity::basic::Worker,
    runtime::{EngineActivity, WorkerRuntime},
};
use tokio::time::error::Elapsed;

use crate::{
    routers::{
        common::{
            placement::{RequestEnd, SharedEnd},
            sse::SseSender,
        },
        grpc::{
            multimodal::{log_mm_timing_enabled, mm_rdma_exporter},
            utils::tonic_ext::TonicStatusExt,
            zmq_client::ZmqGenerateStream,
        },
    },
    sync_barrier::SyncBox,
};

mod embed;
mod logprobs;
mod multimodal;
mod request;
mod shm;

pub(crate) use smg_grpc_client::media_identity::identity as vllm_mm_identity;

use self::shm::vllm_mm_hash_identity;
pub use self::{
    embed::{ProtoEmbedComplete, ProtoEmbedRequest},
    logprobs::{ProtoInputLogProbs, ProtoOutputLogProbs},
    multimodal::{
        ChunkSemantics, MultimodalData, SglangMultimodalData, TensorBytes, TokenSpeedModality,
        TokenSpeedMultimodalData, TokenSpeedMultimodalItem, TokenSpeedTensor,
        TokenSpeedTensorStorage, TrtllmMultimodalData, VllmMultimodalData,
    },
    request::{AnswerConstraint, ProtoGenerateRequest, ProtoRequest},
    shm::{
        cleanup_mm_shm_handles, collect_tokenspeed_generate_request_shm_handles,
        collect_tokenspeed_multimodal_inputs_shm_handles,
        collect_vllm_generate_request_shm_handles, mm_shm_dev_writable, write_epd_shm_with,
        write_tokenspeed_shm_with, EpdShmGuard,
    },
};
pub(crate) use self::{
    multimodal::{stage_tokenspeed_tensor_rdma, EncodeItemBootstrapInfo},
    request::VLLM_MROPE_GRID_KEYS,
    shm::{
        cleanup_generate_request_shm, cleanup_tokenspeed_items_encoder_shm,
        finish_tokenspeed_request, finish_vllm_request, ShmCleanupGuard, ShmSendGuard,
    },
};

/// One response read from an engine's generate stream, for any backend.
pub enum ProtoGenerateResponse {
    Sglang(Box<sglang::GenerateResponse>),
    Vllm(Box<vllm::GenerateResponse>),
    Trtllm(Box<trtllm::GenerateResponse>),
    Mlx(Box<mlx::GenerateResponse>),
    TokenSpeed(Box<tokenspeed::GenerateResponse>),
}

impl ProtoGenerateResponse {
    /// A fanned-out n>1 sample reports index 0 from its own engine request; the fan-out restamps it
    /// with the sample's position.
    pub fn set_index(&mut self, index: u32) {
        match self {
            Self::Sglang(resp) => match resp.response.as_mut() {
                Some(sglang::generate_response::Response::Chunk(chunk)) => chunk.index = index,
                Some(sglang::generate_response::Response::Complete(complete)) => {
                    complete.index = index;
                }
                None => {}
            },
            Self::Vllm(resp) => match resp.response.as_mut() {
                Some(vllm::generate_response::Response::Chunk(chunk)) => chunk.index = index,
                Some(vllm::generate_response::Response::Complete(complete)) => {
                    complete.index = index;
                }
                None => {}
            },
            Self::Trtllm(resp) => match resp.response.as_mut() {
                Some(trtllm::generate_response::Response::Chunk(chunk)) => {
                    chunk.sequence_index = index;
                }
                Some(trtllm::generate_response::Response::Complete(complete)) => {
                    complete.sequence_index = index;
                }
                None => {}
            },
            Self::Mlx(resp) => match resp.response.as_mut() {
                Some(mlx::generate_response::Response::Chunk(chunk)) => chunk.index = index,
                Some(mlx::generate_response::Response::Complete(complete)) => {
                    complete.index = index;
                }
                None => {}
            },
            Self::TokenSpeed(resp) => match resp.response.as_mut() {
                Some(tokenspeed::generate_response::Response::Chunk(chunk)) => {
                    chunk.index = index;
                }
                Some(tokenspeed::generate_response::Response::Complete(complete)) => {
                    complete.index = index;
                }
                None => {}
            },
        }
    }

    /// The decode side reports the prefix it was handed as cached, so its own number is the
    /// transfer's size, not the request's cache hit.
    pub fn restamp_cached_tokens(&mut self, prefill: &PrefillCachedTokens) {
        match self {
            Self::Sglang(resp) => match resp.response.as_mut() {
                Some(sglang::generate_response::Response::Chunk(chunk)) => {
                    prefill.restamp(chunk.index, &mut chunk.cached_tokens);
                }
                Some(sglang::generate_response::Response::Complete(complete)) => {
                    prefill.restamp(complete.index, &mut complete.cached_tokens);
                }
                None => {}
            },
            Self::Vllm(resp) => match resp.response.as_mut() {
                Some(vllm::generate_response::Response::Chunk(chunk)) => {
                    prefill.restamp(chunk.index, &mut chunk.cached_tokens);
                }
                Some(vllm::generate_response::Response::Complete(complete)) => {
                    prefill.restamp(complete.index, &mut complete.cached_tokens);
                }
                None => {}
            },
            Self::Trtllm(resp) => match resp.response.as_mut() {
                Some(trtllm::generate_response::Response::Chunk(chunk)) => {
                    prefill.restamp(chunk.sequence_index, &mut chunk.cached_tokens);
                }
                Some(trtllm::generate_response::Response::Complete(complete)) => {
                    prefill.restamp(complete.sequence_index, &mut complete.cached_tokens);
                }
                None => {}
            },
            Self::Mlx(resp) => match resp.response.as_mut() {
                Some(mlx::generate_response::Response::Chunk(chunk)) => {
                    prefill.restamp(chunk.index, &mut chunk.cached_tokens);
                }
                Some(mlx::generate_response::Response::Complete(complete)) => {
                    prefill.restamp(complete.index, &mut complete.cached_tokens);
                }
                None => {}
            },
            Self::TokenSpeed(resp) => match resp.response.as_mut() {
                Some(tokenspeed::generate_response::Response::Chunk(chunk)) => {
                    prefill.restamp(chunk.index, &mut chunk.cached_tokens);
                }
                Some(tokenspeed::generate_response::Response::Complete(complete)) => {
                    prefill.restamp(complete.index, &mut complete.cached_tokens);
                }
                None => {}
            },
        }
    }

    /// Whether this is a `Complete` the engine finished with reason `"error"`.
    pub fn engine_error(&self) -> bool {
        match self {
            Self::Sglang(resp) => matches!(
                &resp.response,
                Some(sglang::generate_response::Response::Complete(c)) if c.finish_reason == "error"
            ),
            Self::Vllm(resp) => matches!(
                &resp.response,
                Some(vllm::generate_response::Response::Complete(c)) if c.finish_reason == "error"
            ),
            Self::Trtllm(resp) => matches!(
                &resp.response,
                Some(trtllm::generate_response::Response::Complete(c)) if c.finish_reason == "error"
            ),
            Self::Mlx(resp) => matches!(
                &resp.response,
                Some(mlx::generate_response::Response::Complete(c)) if c.finish_reason == "error"
            ),
            Self::TokenSpeed(resp) => matches!(
                &resp.response,
                Some(tokenspeed::generate_response::Response::Complete(c)) if c.finish_reason == "error"
            ),
        }
    }

    /// The Rust servicers end an aborted choice with a complete whose `finish_reason` is "abort",
    /// in place of a status.
    pub fn is_output(&self) -> bool {
        let finished = |reason: &str| !matches!(reason, "abort" | "error");
        match self {
            Self::Sglang(resp) => match &resp.response {
                Some(sglang::generate_response::Response::Chunk(_)) => true,
                Some(sglang::generate_response::Response::Complete(c)) => {
                    finished(&c.finish_reason)
                }
                None => false,
            },
            Self::Vllm(resp) => match &resp.response {
                Some(vllm::generate_response::Response::Chunk(_)) => true,
                Some(vllm::generate_response::Response::Complete(c)) => finished(&c.finish_reason),
                None => false,
            },
            Self::Trtllm(resp) => match &resp.response {
                Some(trtllm::generate_response::Response::Chunk(_)) => true,
                Some(trtllm::generate_response::Response::Complete(c)) => {
                    finished(&c.finish_reason)
                }
                None => false,
            },
            Self::Mlx(resp) => match &resp.response {
                Some(mlx::generate_response::Response::Chunk(_)) => true,
                Some(mlx::generate_response::Response::Complete(c)) => finished(&c.finish_reason),
                None => false,
            },
            Self::TokenSpeed(resp) => match &resp.response {
                Some(tokenspeed::generate_response::Response::Chunk(_)) => true,
                Some(tokenspeed::generate_response::Response::Complete(c)) => {
                    finished(&c.finish_reason)
                }
                None => false,
            },
        }
    }

    /// Whether this frame carries neither a chunk nor a terminal completion (for example, a late
    /// SGLang preprocessing `media_identity` control frame).
    pub(crate) fn is_control_frame(&self) -> bool {
        match self {
            Self::Sglang(resp) => resp.response.is_none(),
            Self::Vllm(resp) => resp.response.is_none(),
            Self::Trtllm(resp) => resp.response.is_none(),
            Self::Mlx(resp) => resp.response.is_none(),
            Self::TokenSpeed(resp) => resp.response.is_none(),
        }
    }

    pub(crate) fn is_complete(&self) -> bool {
        match self {
            Self::Sglang(r) => matches!(
                r.response,
                Some(sglang::generate_response::Response::Complete(_))
            ),
            Self::Vllm(r) => matches!(
                r.response,
                Some(vllm::generate_response::Response::Complete(_))
            ),
            Self::Trtllm(r) => matches!(
                r.response,
                Some(trtllm::generate_response::Response::Complete(_))
            ),
            Self::Mlx(r) => matches!(
                r.response,
                Some(mlx::generate_response::Response::Complete(_))
            ),
            Self::TokenSpeed(r) => matches!(
                r.response,
                Some(tokenspeed::generate_response::Response::Complete(_))
            ),
        }
    }

    pub(crate) fn carries_output_tokens(&self) -> bool {
        macro_rules! carries {
            ($wire:ident, $response:expr) => {
                match &$response.response {
                    Some($wire::generate_response::Response::Chunk(chunk)) => {
                        !chunk.token_ids.is_empty()
                    }
                    Some($wire::generate_response::Response::Complete(complete)) => {
                        complete.completion_tokens > 0
                            && !matches!(complete.finish_reason.as_str(), "abort" | "error")
                    }
                    None => false,
                }
            };
        }
        match self {
            Self::Sglang(response) => carries!(sglang, response),
            Self::Vllm(response) => carries!(vllm, response),
            Self::Trtllm(response) => carries!(trtllm, response),
            Self::Mlx(response) => carries!(mlx, response),
            Self::TokenSpeed(response) => carries!(tokenspeed, response),
        }
    }

    /// The prompt tokens the engine reports served from its prefix cache, on a chunk or a complete;
    /// zero when it reports none.
    pub fn cached_tokens(&self) -> u32 {
        match self {
            Self::Sglang(resp) => match &resp.response {
                Some(sglang::generate_response::Response::Chunk(c)) => c.cached_tokens,
                Some(sglang::generate_response::Response::Complete(c)) => c.cached_tokens,
                None => 0,
            },
            Self::Vllm(resp) => match &resp.response {
                Some(vllm::generate_response::Response::Chunk(c)) => c.cached_tokens,
                Some(vllm::generate_response::Response::Complete(c)) => c.cached_tokens,
                None => 0,
            },
            Self::Trtllm(resp) => match &resp.response {
                Some(trtllm::generate_response::Response::Chunk(c)) => c.cached_tokens,
                Some(trtllm::generate_response::Response::Complete(c)) => c.cached_tokens,
                None => 0,
            },
            Self::Mlx(resp) => match &resp.response {
                Some(mlx::generate_response::Response::Chunk(c)) => c.cached_tokens,
                Some(mlx::generate_response::Response::Complete(c)) => c.cached_tokens,
                None => 0,
            },
            Self::TokenSpeed(resp) => match &resp.response {
                Some(tokenspeed::generate_response::Response::Chunk(c)) => c.cached_tokens,
                Some(tokenspeed::generate_response::Response::Complete(c)) => c.cached_tokens,
                None => 0,
            },
        }
    }

    fn frame_counts(&self) -> Option<FrameCounts> {
        macro_rules! of_frame {
            ($wire:ident, $r:expr, $idx:ident, $is_delta:expr) => {
                match &$r.response {
                    Some($wire::generate_response::Response::Complete(c)) => Some(FrameCounts {
                        index: c.$idx,
                        prompt: c.prompt_tokens,
                        tokens: c.completion_tokens,
                        chunk_reported: None,
                        cached: c.cached_tokens,
                        is_delta: $is_delta,
                    }),
                    Some($wire::generate_response::Response::Chunk(c)) => Some(FrameCounts {
                        index: c.$idx,
                        prompt: c.prompt_tokens,
                        tokens: c.token_ids.len() as u32,
                        chunk_reported: Some(c.completion_tokens),
                        cached: c.cached_tokens,
                        is_delta: $is_delta,
                    }),
                    None => None,
                }
            };
        }
        match self {
            Self::Sglang(r) => of_frame!(sglang, r, index, false),
            Self::Vllm(r) => of_frame!(vllm, r, index, true),
            Self::Trtllm(r) => of_frame!(trtllm, r, sequence_index, false),
            Self::Mlx(r) => of_frame!(mlx, r, index, false),
            Self::TokenSpeed(r) => of_frame!(tokenspeed, r, index, false),
        }
    }

    // Always in line: its one caller is the prefill relay's timed wait, and on the hint alone the
    // optimizer keeps a by-value method of this size as a call of its own there.
    #[inline(always)]
    pub(crate) fn into_prepared_layout(self) -> Option<Vec<u8>> {
        match self {
            Self::Sglang(response)
                if response.response.is_none() && !response.prepared_input.is_empty() =>
            {
                Some(response.prepared_input)
            }
            Self::Sglang(_)
            | Self::Vllm(_)
            | Self::Trtllm(_)
            | Self::Mlx(_)
            | Self::TokenSpeed(_) => None,
        }
    }

    /// The chunk or complete this response carries, or `None` when it carries neither.
    pub fn into_response(self) -> ProtoResponseVariant {
        match self {
            Self::Sglang(resp) => match resp.response {
                Some(sglang::generate_response::Response::Chunk(chunk)) => {
                    ProtoResponseVariant::Chunk(ProtoGenerateStreamChunk::Sglang(chunk))
                }
                Some(sglang::generate_response::Response::Complete(complete)) => {
                    ProtoResponseVariant::Complete(ProtoGenerateComplete::Sglang(complete))
                }
                None => ProtoResponseVariant::None,
            },
            Self::Vllm(resp) => match resp.response {
                Some(vllm::generate_response::Response::Chunk(chunk)) => {
                    ProtoResponseVariant::Chunk(ProtoGenerateStreamChunk::Vllm(chunk))
                }
                Some(vllm::generate_response::Response::Complete(complete)) => {
                    ProtoResponseVariant::Complete(ProtoGenerateComplete::Vllm(Box::new(complete)))
                }
                None => ProtoResponseVariant::None,
            },
            Self::Trtllm(resp) => match resp.response {
                Some(trtllm::generate_response::Response::Chunk(chunk)) => {
                    ProtoResponseVariant::Chunk(ProtoGenerateStreamChunk::Trtllm(chunk))
                }
                Some(trtllm::generate_response::Response::Complete(complete)) => {
                    ProtoResponseVariant::Complete(ProtoGenerateComplete::Trtllm(complete))
                }
                None => ProtoResponseVariant::None,
            },
            Self::Mlx(resp) => match resp.response {
                Some(mlx::generate_response::Response::Chunk(chunk)) => {
                    ProtoResponseVariant::Chunk(ProtoGenerateStreamChunk::Mlx(chunk))
                }
                Some(mlx::generate_response::Response::Complete(complete)) => {
                    ProtoResponseVariant::Complete(ProtoGenerateComplete::Mlx(complete))
                }
                None => ProtoResponseVariant::None,
            },
            Self::TokenSpeed(resp) => match resp.response {
                Some(tokenspeed::generate_response::Response::Chunk(chunk)) => {
                    ProtoResponseVariant::Chunk(ProtoGenerateStreamChunk::TokenSpeed(chunk))
                }
                Some(tokenspeed::generate_response::Response::Complete(complete)) => {
                    ProtoResponseVariant::Complete(ProtoGenerateComplete::TokenSpeed(complete))
                }
                None => ProtoResponseVariant::None,
            },
        }
    }
}

/// What a generate response carries: a chunk, a complete, or nothing.
pub enum ProtoResponseVariant {
    Chunk(ProtoGenerateStreamChunk),
    Complete(ProtoGenerateComplete),
    None,
}

macro_rules! wire_field {
    ($on:expr, $c:ident => $read:expr) => {
        match $on {
            Self::Sglang($c) => $read,
            Self::Vllm($c) => $read,
            Self::Trtllm($c) => $read,
            Self::Mlx($c) => $read,
            Self::TokenSpeed($c) => $read,
        }
    };
    ($on:expr, $c:ident => $read:expr, Mlx => $none:expr) => {
        match $on {
            Self::Sglang($c) => $read,
            Self::Vllm($c) => $read,
            Self::Trtllm($c) => $read,
            Self::TokenSpeed($c) => $read,
            Self::Mlx(_) => $none,
        }
    };
}

macro_rules! engine_response_basics {
    () => {
        /// How this response's payloads relate to the earlier ones of its stream: `Delta` in vLLM's
        /// form, which every ZMQ engine's answer takes too, and `Cumulative` in the others.
        pub fn chunk_semantics(&self) -> ChunkSemantics {
            match self {
                Self::Vllm(_) => ChunkSemantics::Delta,
                Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                    ChunkSemantics::Cumulative
                }
            }
        }

        /// The index of this output when n>1 was requested (0-indexed).
        pub fn index(&self) -> u32 {
            match self {
                Self::Sglang(c) => c.index,
                Self::Vllm(c) => c.index,
                Self::Trtllm(c) => c.sequence_index,
                Self::Mlx(c) => c.index,
                Self::TokenSpeed(c) => c.index,
            }
        }

        pub fn prompt_tokens(&self) -> u32 {
            wire_field!(self, c => c.prompt_tokens)
        }

        /// The running count on a chunk, the total on a `Complete`.
        pub fn completion_tokens(&self) -> u32 {
            wire_field!(self, c => c.completion_tokens)
        }

        pub fn cached_tokens(&self) -> u32 {
            wire_field!(self, c => c.cached_tokens)
        }

        /// A speculative step past the token limit is counted whole as reasoning while the
        /// completion count stops at the limit, hence the clamp.
        pub fn reasoning_tokens(&self) -> u32 {
            match self {
                Self::Sglang(c) => c.reasoning_tokens.min(c.completion_tokens),
                Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => 0,
            }
        }

        /// The weight version the engine reported for this response; `None` unless a TokenSpeed
        /// engine reported one.
        pub fn weight_version(&self) -> Option<&str> {
            match self {
                Self::TokenSpeed(c) => c
                    .weight_version
                    .as_deref()
                    .filter(|v| is_reported_version(v)),
                Self::Sglang(_) | Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => None,
            }
        }
    };
}

#[derive(Clone)]
pub enum ProtoGenerateStreamChunk {
    Sglang(sglang::GenerateStreamChunk),
    Vllm(vllm::GenerateStreamChunk),
    Trtllm(trtllm::GenerateStreamChunk),
    Mlx(mlx::GenerateStreamChunk),
    TokenSpeed(tokenspeed::GenerateStreamChunk),
}

impl ProtoGenerateStreamChunk {
    engine_response_basics!();

    pub fn token_ids(&self) -> &[u32] {
        match self {
            Self::Sglang(c) => &c.token_ids,
            Self::Vllm(c) => &c.token_ids,
            Self::Trtllm(c) => &c.token_ids,
            Self::Mlx(c) => &c.token_ids,
            Self::TokenSpeed(c) => &c.token_ids,
        }
    }

    /// The output's logprobs, read in place; `None` when the engine sent none
    /// ([`ProtoOutputLogProbs::trtllm`] reads that wire's empty list as none).
    pub fn output_logprobs(&self) -> Option<ProtoOutputLogProbs<'_>> {
        match self {
            Self::Sglang(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Sglang),
            Self::Vllm(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Vllm),
            Self::Trtllm(c) => ProtoOutputLogProbs::trtllm(&c.logprobs),
            Self::Mlx(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Mlx),
            Self::TokenSpeed(c) => c
                .output_logprobs
                .as_ref()
                .map(ProtoOutputLogProbs::TokenSpeed),
        }
    }
}

/// TokenSpeed stamps the literal `"default"` when never given a version; it must not shadow a
/// registration label, like an empty string.
fn is_reported_version(version: &str) -> bool {
    !version.is_empty() && version != "default"
}

/// The final response of a generate stream, for any backend.
#[derive(Clone)]
pub enum ProtoGenerateComplete {
    Sglang(sglang::GenerateComplete),
    Vllm(Box<vllm::GenerateComplete>),
    Trtllm(trtllm::GenerateComplete),
    Mlx(mlx::GenerateComplete),
    TokenSpeed(tokenspeed::GenerateComplete),
}

impl ProtoGenerateComplete {
    engine_response_basics!();

    /// Panics unless this is an SGLang complete, which it returns.
    #[expect(
        clippy::panic,
        reason = "typed accessor: the caller guarantees the variant"
    )]
    pub fn as_sglang(&self) -> &sglang::GenerateComplete {
        match self {
            Self::Sglang(complete) => complete,
            _ => panic!("Expected SGLang GenerateComplete"),
        }
    }

    pub fn finish_reason(&self) -> &str {
        match self {
            Self::Sglang(c) => &c.finish_reason,
            Self::Vllm(c) => &c.finish_reason,
            Self::Trtllm(c) => &c.finish_reason,
            Self::Mlx(c) => &c.finish_reason,
            Self::TokenSpeed(c) => &c.finish_reason,
        }
    }

    /// The stop that ended the output, a token id as a JSON number or a stop string as a JSON
    /// string; `None` when no stop matched.
    pub fn matched_stop_json(&self) -> Option<serde_json::Value> {
        macro_rules! convert {
            ($oneof:expr, $token_id:path, $stop_str:path) => {
                $oneof.as_ref().map(|m| match m {
                    $token_id(id) => serde_json::Value::Number((*id).into()),
                    $stop_str(s) => serde_json::Value::String(s.clone()),
                })
            };
        }
        match self {
            Self::Sglang(c) => convert!(
                &c.matched_stop,
                SglangMatchedStop::MatchedTokenId,
                SglangMatchedStop::MatchedStopStr
            ),
            Self::Vllm(c) => convert!(
                &c.matched_stop,
                VllmMatchedStop::MatchedTokenId,
                VllmMatchedStop::MatchedStopStr
            ),
            Self::Trtllm(c) => convert!(
                &c.matched_stop,
                TrtllmMatchedStop::MatchedTokenId,
                TrtllmMatchedStop::MatchedStopStr
            ),
            Self::Mlx(c) => c
                .matched_stop_token_id
                .map(|id| serde_json::Value::Number(id.into())),
            Self::TokenSpeed(c) => convert!(
                &c.matched_stop,
                TokenSpeedMatchedStop::MatchedTokenId,
                TokenSpeedMatchedStop::MatchedStopStr
            ),
        }
    }

    /// The generated token ids, without the prompt's.
    pub fn output_ids(&self) -> &[u32] {
        match self {
            Self::Sglang(c) => &c.output_ids,
            Self::Vllm(c) => &c.output_ids,
            Self::Trtllm(c) => &c.output_token_ids,
            Self::Mlx(c) => &c.output_ids,
            Self::TokenSpeed(c) => &c.output_ids,
        }
    }

    pub fn spec_accepted_tokens(&self) -> u32 {
        wire_field!(self, c => c.spec_accepted_tokens, Mlx => 0)
    }

    pub fn spec_draft_tokens(&self) -> u32 {
        wire_field!(self, c => c.spec_draft_tokens, Mlx => 0)
    }

    /// The prompt's logprobs, read in place; `None` when the engine sent none, always so for MLX
    /// and TokenSpeed.
    pub fn input_logprobs(&self) -> Option<ProtoInputLogProbs<'_>> {
        match self {
            Self::Sglang(c) => c
                .input_logprobs
                .as_ref()
                .map(|lp| ProtoInputLogProbs::Sglang(Cow::Borrowed(lp))),
            Self::Vllm(c) => c
                .input_logprobs
                .as_ref()
                .map(|lp| ProtoInputLogProbs::Vllm(Cow::Borrowed(lp))),
            Self::Trtllm(c) => ProtoInputLogProbs::trtllm(Cow::Borrowed(&c.prompt_logprobs)),
            Self::Mlx(_) | Self::TokenSpeed(_) => None,
        }
    }

    /// The input/prompt logprobs moved out of this answer whole, for a holder that outlives it; the
    /// answer keeps none.
    pub fn take_input_logprobs(&mut self) -> Option<ProtoInputLogProbs<'static>> {
        match self {
            Self::Sglang(c) => c
                .input_logprobs
                .take()
                .map(|lp| ProtoInputLogProbs::Sglang(Cow::Owned(lp))),
            Self::Vllm(c) => c
                .input_logprobs
                .take()
                .map(|lp| ProtoInputLogProbs::Vllm(Cow::Owned(lp))),
            Self::Trtllm(c) => {
                ProtoInputLogProbs::trtllm(Cow::Owned(std::mem::take(&mut c.prompt_logprobs)))
            }
            Self::Mlx(_) | Self::TokenSpeed(_) => None,
        }
    }

    /// The output's logprobs, read in place; `None` when the engine sent none
    /// ([`ProtoOutputLogProbs::trtllm`] reads that wire's empty list as none).
    pub fn output_logprobs(&self) -> Option<ProtoOutputLogProbs<'_>> {
        match self {
            Self::Sglang(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Sglang),
            Self::Vllm(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Vllm),
            Self::Trtllm(c) => ProtoOutputLogProbs::trtllm(&c.logprobs),
            Self::Mlx(c) => c.output_logprobs.as_ref().map(ProtoOutputLogProbs::Mlx),
            Self::TokenSpeed(c) => c
                .output_logprobs
                .as_ref()
                .map(ProtoOutputLogProbs::TokenSpeed),
        }
    }

    /// Takes the media identity a vLLM prefill side returned for its processed references; `None`
    /// when it sent none and for every other backend.
    pub fn take_media_identity(&mut self) -> Option<vllm::MediaIdentity> {
        match self {
            Self::Vllm(c) => c.media_identity.take(),
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => None,
        }
    }

    /// Take the opaque connector KV-transfer params JSON returned by the engine (vLLM only): the
    /// text is moved out, not copied; an empty one reads as none.
    pub fn take_kv_transfer_params_json(&mut self) -> Option<String> {
        match self {
            Self::Vllm(c) => c.kv_transfer_params_json.take().filter(|s| !s.is_empty()),
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => None,
        }
    }
}

/// A generate response stream from any backend, or one of the gateway's wrappers around one.
pub enum ProtoStream {
    Sglang(SglangStream),
    Vllm(VllmStream),
    Trtllm(TrtllmStream),
    Mlx(MlxStream),
    TokenSpeed(TokenSpeedStream),
    /// Auto-aborts on drop, so `mark_completed` is a no-op.
    Zmq(ZmqGenerateStream),
    Fanout(FanoutStream),
    Tracked(SyncBox<TrackedStream>),
    DecodeSide(SyncBox<DecodeStream>),
    Ahead(SyncBox<AheadStream>),
    Watched(SyncBox<WatchedStream>),
    Reported(SyncBox<ReportedStream>),
    /// Wire-level one-shot cooldown: cools the worker once on the first connection-failure read.
    Cooled(SyncBox<CooledInner>),
}
pub type CooledInner = (ProtoStream, Option<Arc<dyn Worker>>, Option<ShmSendGuard>);

/// Lies under the stream's tracked layer and is the one reader that tells a worker's end from a
/// client's leaving; a stream dropped early still flushes counts gathered so far.
pub struct ReportedStream {
    inner: ProtoStream,
    end: CountedEnd,
    among: Option<Arc<SharedEnd>>,
    noted: Option<Arc<AtomicU32>>,
}

// Validated requests cap `n` at 128; bound the per-choice table against stray backend indices
// and sum overflow `Complete` frames inline.
const MAX_REPORTED_CHOICES: usize = 4096;

struct FrameCounts {
    index: u32,
    prompt: u32,
    tokens: u32,
    chunk_reported: Option<u32>,
    cached: u32,
    is_delta: bool,
}

/// Clean delta ends count chunks (`CompletionTokenTracker` parity); error `Complete` takes max.
#[derive(Clone, Copy, Default)]
struct ChoiceTokens {
    chunk_tokens: Option<u32>,
    chunk_reported: u32,
    completed: Option<u32>,
    error_complete: bool,
    cached: u32,
}

impl ChoiceTokens {
    #[inline(always)]
    fn output(self, is_delta: bool) -> u32 {
        match (is_delta, self.chunk_tokens, self.completed) {
            (true, Some(n), _) if !self.error_complete => n,
            (true, chunks, c) => chunks.unwrap_or(0).max(c.unwrap_or(0)),
            (false, _, Some(n)) => n,
            (false, chunks, None) => chunks.unwrap_or(0).max(self.chunk_reported),
        }
    }
}

#[derive(Default)]
pub(crate) struct CountedEnd {
    handle: RequestEnd,
    tokens_in: u32,
    tokens_cached: u32,
    choice0: ChoiceTokens,
    extra_choices: Vec<ChoiceTokens>,
    overflow_completed: u32,
    completed_cached: u32,
    is_delta: bool,
    side: Side,
    ttft_stated: bool,
    ttft_from: Option<Instant>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Side {
    #[default]
    Single,
    Decode,
    Prefill,
}

impl CountedEnd {
    fn for_single(handle: RequestEnd) -> Self {
        Self {
            handle,
            ..Self::default()
        }
    }

    fn for_decode(handle: RequestEnd) -> Self {
        Self {
            handle,
            side: Side::Decode,
            ..Self::default()
        }
    }

    fn for_prefill() -> Self {
        Self {
            side: Side::Prefill,
            ..Self::default()
        }
    }

    #[inline]
    fn attach_decode_prefill(&mut self, prefill: &PrefillCachedTokens) {
        self.side = Side::Decode;
        self.tokens_cached = prefill.greatest();
    }

    #[inline]
    fn attach_ttft(
        &mut self,
        ttft_from: &mut Option<Instant>,
        held_ttft: Option<&(Instant, Instant)>,
    ) {
        self.ttft_from = ttft_from.take();
        self.ttft_stated = held_ttft.is_some();
    }

    #[inline(always)]
    fn awaiting_ttft(&self) -> bool {
        self.ttft_from.is_some()
    }

    #[inline(always)]
    fn observe_ttft(
        &mut self,
        among: Option<&SharedEnd>,
        read_ahead: Option<Instant>,
        more_ahead: bool,
        carries_output: impl FnOnce() -> bool,
    ) {
        if let Some(from) = self.ttft_from {
            if (!self.ttft_stated || read_ahead.is_some()) && carries_output() {
                let read_at = read_ahead.unwrap_or_else(Instant::now);
                self.record_first_token(among, from, read_at, more_ahead);
            } else if self.ttft_stated && !more_ahead {
                self.ttft_from = None;
            }
        }
    }

    #[inline(never)]
    fn record_first_token(
        &mut self,
        among: Option<&SharedEnd>,
        from: Instant,
        read_at: Instant,
        more_ahead: bool,
    ) {
        self.ttft_stated = true;
        if !more_ahead {
            self.ttft_from = None;
        }
        match among {
            Some(shared) => shared.state_ttft(from, read_at),
            None => self.handle.state_ttft(from, read_at),
        }
    }

    #[inline(always)]
    fn choice_mut(&mut self, index: u32) -> Option<&mut ChoiceTokens> {
        if index == 0 {
            return Some(&mut self.choice0);
        }
        let slot = usize::try_from(index - 1)
            .ok()
            .filter(|&s| s < MAX_REPORTED_CHOICES - 1)?;
        if self.extra_choices.len() <= slot {
            self.extra_choices.resize(slot + 1, ChoiceTokens::default());
        }
        self.extra_choices.get_mut(slot)
    }

    #[inline(always)]
    fn record_frame_for_side(&mut self, f: FrameCounts, err: bool, noted: Option<&AtomicU32>) {
        if self.side != Side::Prefill {
            self.record_frame(f, err);
        } else if !err || f.prompt != 0 || f.cached != 0 {
            self.note_prefill_cached(f.index, f.cached, f.chunk_reported.is_none(), noted);
        }
    }

    #[inline(always)]
    fn record_frame(&mut self, f: FrameCounts, err: bool) {
        self.is_delta = f.is_delta;
        self.tokens_in = self.tokens_in.max(f.prompt);
        let update_cached = !err || f.prompt != 0 || f.cached != 0;
        if f.chunk_reported.is_none() && update_cached {
            self.completed_cached = self.completed_cached.max(f.cached);
        }
        let Some(c) = self.choice_mut(f.index) else {
            if f.chunk_reported.is_none() {
                self.overflow_completed = self.overflow_completed.saturating_add(f.tokens);
            }
            return;
        };
        if let Some(reported) = f.chunk_reported {
            c.cached = f.cached;
            c.chunk_tokens = Some(c.chunk_tokens.unwrap_or(0).saturating_add(f.tokens));
            c.chunk_reported = c.chunk_reported.max(reported);
        } else {
            if update_cached {
                c.cached = 0;
            }
            if !err || f.tokens != 0 {
                c.error_complete |= err;
                c.completed = Some(if err {
                    f.tokens
                        .max(c.chunk_tokens.unwrap_or(0))
                        .max(c.chunk_reported)
                } else {
                    c.completed.unwrap_or(0).saturating_add(f.tokens)
                });
            }
        }
    }

    #[inline(always)]
    fn tokens_out(&self) -> u32 {
        let first = self.choice0.output(self.is_delta);
        self.extra_choices
            .iter()
            .fold(first, |sum, c| sum.saturating_add(c.output(self.is_delta)))
            .saturating_add(self.overflow_completed)
    }

    #[inline(always)]
    fn tokens_cached(&self) -> u32 {
        if self.side == Side::Decode {
            return self.tokens_cached;
        }
        let first = self.choice0.cached.max(self.completed_cached);
        self.extra_choices
            .iter()
            .fold(first, |m, c| m.max(c.cached))
    }

    pub(crate) fn flush_tokens(&self, end: &RequestEnd) {
        let (inp, out) = (self.tokens_in, self.tokens_out());
        if inp != 0 || out != 0 {
            end.add_tokens(inp, out);
            let c = self.tokens_cached().min(inp);
            (c != 0).then(|| end.add_cached_tokens(c));
        }
    }

    pub(crate) fn commit(&self, end: RequestEnd, err: Option<Option<&tonic::Status>>) {
        self.flush_tokens(&end);
        match err {
            None => end.report(200, || true),
            Some(Some(s)) => end.report_with(|| s.end_status()),
            Some(None) => end.report(504, || false),
        }
    }

    /// The prefill side notes the cached count at once, as its reader may stop at this frame and
    /// drop the stream unread.
    #[inline(never)]
    fn note_prefill_cached(
        &mut self,
        index: u32,
        cached: u32,
        is_complete: bool,
        noted: Option<&AtomicU32>,
    ) {
        if is_complete {
            self.completed_cached = self.completed_cached.max(cached);
        }
        if let Some(c) = self.choice_mut(index) {
            c.cached = if is_complete { 0 } else { cached };
        }
        let cached = self.tokens_cached();
        if cached != self.tokens_cached {
            self.tokens_cached = cached;
            if let Some(noted) = noted {
                noted.store(cached, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    fn needs_drop_flush(&self, has_shared: bool) -> bool {
        self.side != Side::Prefill && (!self.handle.is_empty() || has_shared)
    }

    fn override_for_stop(&mut self, tokens_in: u32, tokens_out: u32, tokens_cached: u32) {
        let side = self.side;
        *self = Self {
            handle: std::mem::take(&mut self.handle),
            tokens_in,
            tokens_cached: self.tokens_cached,
            side,
            ..Self::default()
        };
        self.choice0.completed = Some(tokens_out);
        if side == Side::Single {
            self.completed_cached = tokens_cached;
        }
    }

    #[inline(always)]
    fn finish(
        &mut self,
        report: Option<Option<&tonic::Status>>,
        among: &mut Option<Arc<SharedEnd>>,
        noted: Option<&AtomicU32>,
    ) {
        if self.side != Side::Single {
            return self.finish_pair_side(report, among, noted);
        }
        self.tell(report, among.take());
    }

    /// The prefill side tells no end; the decode side takes up what the prefill side noted in their
    /// shared cell, since a pair's prefill is read ahead of its decode's end.
    #[inline(never)]
    fn finish_pair_side(
        &mut self,
        report: Option<Option<&tonic::Status>>,
        among: &mut Option<Arc<SharedEnd>>,
        noted: Option<&AtomicU32>,
    ) {
        if self.side == Side::Prefill {
            return;
        }
        if let Some(noted) = noted {
            self.tokens_cached = noted.load(Ordering::Relaxed);
        }
        self.tell(report, among.take());
    }

    #[inline(always)]
    fn tell(&mut self, report: Option<Option<&tonic::Status>>, shared: Option<Arc<SharedEnd>>) {
        let mut counted = std::mem::take(self);
        let mut end = std::mem::take(&mut counted.handle);
        let tokens_out = counted.tokens_out();
        if counted.tokens_in != 0 || tokens_out != 0 {
            // The cached part is held to the prompt this end states: an end that states no prompt
            // states none of it. A part of zero is stated by no call: nobody stated one.
            let cached = counted.tokens_cached().min(counted.tokens_in);
            match &shared {
                Some(shared) => {
                    shared.add_tokens(counted.tokens_in, tokens_out);
                    if cached != 0 {
                        shared.add_cached_tokens(cached);
                    }
                }
                None => {
                    end.add_tokens(counted.tokens_in, tokens_out);
                    if cached != 0 {
                        end.add_cached_tokens(cached);
                    }
                }
            }
        }
        let Some(failure) = report else {
            return;
        };
        if let Some(shared) = shared {
            end = shared.take(failure.is_some());
        }
        match failure {
            Some(status) => end.report_with(|| status.end_status()),
            None => end.report(200, || true),
        }
    }
}

impl ReportedStream {
    #[inline(always)]
    fn awaiting_ttft(&self) -> bool {
        self.end.awaiting_ttft()
    }

    #[inline]
    fn met(
        &mut self,
        item: Option<&Result<ProtoGenerateResponse, tonic::Status>>,
        read_ahead: Option<Instant>,
        more_ahead: bool,
    ) {
        match item {
            Some(Ok(response)) if response.engine_error() => {
                if let Some(f) = response.frame_counts() {
                    self.end
                        .record_frame_for_side(f, true, self.noted.as_deref());
                }
                self.ended(Some(Some(&tonic::Status::internal(ENGINE_ERROR_MESSAGE))));
            }
            Some(Ok(response)) => {
                self.end
                    .observe_ttft(self.among.as_deref(), read_ahead, more_ahead, || {
                        response.carries_output_tokens()
                    });
                if let Some(f) = response.frame_counts() {
                    self.end
                        .record_frame_for_side(f, false, self.noted.as_deref());
                }
            }
            Some(Err(status)) => self.ended(Some(Some(status))),
            None => self.ended(Some(None)),
        }
    }

    #[inline]
    fn first_token(&mut self, from: Instant, read_at: Instant, more_ahead: bool) {
        self.end
            .record_first_token(self.among.as_deref(), from, read_at, more_ahead);
    }

    fn override_for_stop(&mut self, tokens_in: u32, tokens_out: u32, tokens_cached: u32) {
        self.end
            .override_for_stop(tokens_in, tokens_out, tokens_cached);
        self.ended(Some(None));
    }

    #[inline(always)]
    fn ended(&mut self, report: Option<Option<&tonic::Status>>) {
        self.end
            .finish(report, &mut self.among, self.noted.as_deref());
    }
}

impl Drop for ReportedStream {
    fn drop(&mut self) {
        if self.end.needs_drop_flush(self.among.is_some()) {
            self.ended(None);
        }
    }
}

/// Nothing is booked for the held item: whatever tracks the stream later books the item when its
/// reader meets it.
pub struct AheadStream {
    inner: ProtoStream,
    first: Option<Result<ProtoGenerateResponse, tonic::Status>>,
    read_at: Instant,
}

/// A [`ProtoStream`] read for one client, which ends the moment that client's response channel
/// closes.
pub struct WatchedStream {
    inner: Option<ProtoStream>,
    client_gone: ClientGone,
    request_id: String,
}

pub(crate) struct ClientGone {
    client: SseSender,
    wait: Pin<Box<dyn Future<Output = ()> + Send + Sync>>,
    waker: Option<Waker>,
}

impl ClientGone {
    pub(crate) fn of(client: &SseSender) -> Self {
        let sender = client.clone();
        Self {
            client: client.clone(),
            wait: Box::pin(async move { sender.closed().await }),
            waker: None,
        }
    }

    /// The closed flag is read first so a busy `source` cannot outrun it; the channel raises the
    /// flag before it wakes the waker.
    pub(crate) fn poll_read<T>(
        &mut self,
        cx: &mut Context<'_>,
        source: impl FnOnce(&mut Context<'_>) -> Poll<T>,
    ) -> Poll<Option<T>> {
        if self.client.is_closed() {
            return Poll::Ready(None);
        }
        if let Poll::Ready(item) = source(cx) {
            return Poll::Ready(Some(item));
        }
        if self
            .waker
            .as_ref()
            .is_some_and(|waker| waker.will_wake(cx.waker()))
        {
            return Poll::Pending;
        }
        if self.wait.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        self.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

impl WatchedStream {
    fn client_left(&mut self) {
        self.inner = None;
        tracing::debug!(
            request_id = %self.request_id,
            "Client left during the stream; the request was aborted on the engine"
        );
    }
}

/// A decode side's tracking sits inside this wrapper, so a [`PrefillTicket`] reads the engine's own
/// `cached_tokens`, not the restamped value.
pub struct DecodeStream {
    inner: ProtoStream,
    prefill: PrefillCachedTokens,
}

/// The prefix-cache hit of a disaggregated request, by sample index, as its prefill side reported
/// it on each `Complete`.
#[derive(Debug, Clone, Default)]
pub struct PrefillCachedTokens {
    by_index: HashMap<u32, u32>,
}

impl PrefillCachedTokens {
    /// Record a prefill `Complete`'s cache hit under its sample index.
    pub fn note(&mut self, complete: &ProtoGenerateComplete) {
        self.by_index
            .insert(complete.index(), complete.cached_tokens());
    }

    /// Whether no prefill completion was recorded (a stream another stage drained, or a prefill
    /// side that ended without one).
    pub fn is_empty(&self) -> bool {
        self.by_index.is_empty()
    }

    /// The prefill side's cache hit for sample `index`: the sample's own entry, or the one entry of
    /// a prefill that completed once for the whole request.
    pub fn for_index(&self, index: u32) -> Option<u32> {
        if self.by_index.len() == 1 {
            return self.by_index.values().next().copied();
        }
        self.by_index.get(&index).copied()
    }

    fn restamp(&self, index: u32, cached: &mut u32) {
        if let Some(value) = self.for_index(index) {
            *cached = value;
        }
    }

    fn greatest(&self) -> u32 {
        self.by_index.values().copied().max().unwrap_or(0)
    }
}

/// A [`ProtoStream`] tied to its worker: each response counts as that worker's progress, and the
/// prompt stays pending prefill until the first non-control response (`!is_control_frame()`).
pub struct TrackedStream {
    inner: ProtoStream,
    worker: Arc<dyn Worker>,
    runtime: Option<Arc<WorkerRuntime>>,
    activity: Option<Arc<EngineActivity>>,
    prefill: Option<PrefillTicket>,
    progress: Option<ProgressTicket>,
    output: Option<OutputTicket>,
    samples_success: bool,
    /// A response pulled ahead of the reader is handed to the next `next` as it was: its
    /// bookkeeping ran when it was pulled.
    replay: Option<Option<Result<ProtoGenerateResponse, tonic::Status>>>,
    ttft_from: Option<Instant>,
    held_ttft: Option<(Instant, Instant)>,
}

impl TrackedStream {
    fn book(&mut self, item: Option<&Result<ProtoGenerateResponse, tonic::Status>>) {
        match item {
            Some(Ok(response)) if !response.engine_error() => {
                let now_ms = liveness::now_ms();
                match &self.runtime {
                    Some(runtime) => {
                        if let Some(activity) = &self.activity {
                            activity.note_engine_progress_at(now_ms);
                        }
                        liveness::on_token_contact_on(runtime, &self.worker, now_ms);
                    }
                    None => liveness::on_token_progress_at(&self.worker, now_ms),
                }
                if std::mem::take(&mut self.samples_success) {
                    self.worker.record_outcome(200);
                }
                if self.output.is_none() {
                    self.output = Some(OutputTicket::open(self.activity.clone()));
                }
                if !response.is_control_frame() {
                    if let Some(mut ticket) = self.prefill.take() {
                        ticket.first_response_at(
                            u64::from(response.cached_tokens()),
                            response.is_output(),
                            now_ms,
                        );
                    }
                }
            }
            _ => self.output = None,
        }
    }
}

/// What [`ProtoStream::first_response_within`] found as the stream's first item, held for the
/// reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstItem {
    Response,
    Failure,
    End,
}

impl FirstItem {
    fn of(item: Option<&Result<ProtoGenerateResponse, tonic::Status>>) -> Self {
        match item {
            Some(Ok(r)) if r.engine_error() => Self::Failure,
            Some(Ok(_)) => Self::Response,
            Some(Err(_)) => Self::Failure,
            None => Self::End,
        }
    }
}

struct ProgressTicket {
    activity: Option<Arc<EngineActivity>>,
}

impl ProgressTicket {
    fn open(activity: Option<Arc<EngineActivity>>, now_ms: u64) -> Self {
        if let Some(activity) = &activity {
            activity.note_tracked_started_at(now_ms);
        }
        Self { activity }
    }
}

impl Drop for ProgressTicket {
    fn drop(&mut self) {
        if let Some(activity) = &self.activity {
            activity.note_tracked_ended();
        }
    }
}

struct OutputTicket {
    activity: Option<Arc<EngineActivity>>,
}

impl OutputTicket {
    fn open(activity: Option<Arc<EngineActivity>>) -> Self {
        if let Some(activity) = &activity {
            activity.note_output_started();
        }
        Self { activity }
    }
}

impl Drop for OutputTicket {
    fn drop(&mut self) {
        if let Some(activity) = &self.activity {
            activity.note_output_ended();
        }
    }
}

pub(crate) struct PrefillTicket {
    activity: Option<Arc<EngineActivity>>,
    tokens: u64,
    timed: bool,
    behind_encode: bool,
    cold_encoders: Vec<Arc<EngineActivity>>,
    released: bool,
}

impl PrefillTicket {
    /// Booked before the call is polled because the gRPC servicers send headers with the first
    /// message; a booking at the call's return would time nothing.
    pub(crate) fn book(worker: &Arc<dyn Worker>, prompt_tokens: u64) -> Option<Self> {
        Self::book_at(worker, prompt_tokens, liveness::now_ms())
    }

    pub(crate) fn book_at(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        now_ms: u64,
    ) -> Option<Self> {
        (prompt_tokens > 0)
            .then(|| Self::open(worker.engine_activity(), prompt_tokens, true, now_ms))
    }

    /// Book a prefill side awaiting encode workers, tracking engine-generation cold-start state on
    /// still-cold workers.
    pub(crate) fn book_behind_encode<'a>(
        worker: &Arc<dyn Worker>,
        encoders: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        prompt_tokens: u64,
    ) -> Option<Self> {
        Self::book_behind_encode_at(worker, encoders, prompt_tokens, liveness::now_ms())
    }

    pub(crate) fn book_behind_encode_at<'a>(
        worker: &Arc<dyn Worker>,
        encoders: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        prompt_tokens: u64,
        now_ms: u64,
    ) -> Option<Self> {
        (prompt_tokens > 0).then(|| {
            let now_ms = now_ms.max(1);
            let activity = worker.engine_activity();
            let behind_encode = activity.as_ref().is_some_and(|act| {
                act.note_prefill_started_at(prompt_tokens, true, now_ms);
                let cold = !act.encoded_cold_start_answered();
                if cold {
                    act.note_encoded_cold_start_started_at(now_ms);
                }
                cold
            });
            let mut cold_encoders = Vec::new();
            for encoder in encoders {
                let Some(enc_activity) = encoder.engine_activity() else {
                    continue;
                };
                if enc_activity.encoded_cold_start_answered() {
                    continue;
                }
                if activity
                    .as_ref()
                    .is_some_and(|prefill| Arc::ptr_eq(prefill, &enc_activity))
                    || cold_encoders
                        .iter()
                        .any(|seen| Arc::ptr_eq(seen, &enc_activity))
                {
                    continue;
                }
                enc_activity.note_encoded_cold_start_started_at(now_ms);
                cold_encoders.push(enc_activity);
            }
            Self {
                activity,
                tokens: prompt_tokens,
                timed: true,
                behind_encode,
                cold_encoders,
                released: false,
            }
        })
    }

    fn open(
        activity: Option<Arc<EngineActivity>>,
        prompt_tokens: u64,
        timed: bool,
        now_ms: u64,
    ) -> Self {
        if let Some(activity) = &activity {
            // 0 is the runtime's unset stamp.
            activity.note_prefill_started_at(prompt_tokens, timed, now_ms.max(1));
        }
        Self {
            activity,
            tokens: prompt_tokens,
            timed,
            behind_encode: false,
            cold_encoders: Vec::new(),
            released: false,
        }
    }

    /// Settle this ticket on the prefill stream's first response that is neither an engine error
    /// nor a control frame ([`ProtoGenerateResponse::is_control_frame`]); idempotent so an
    /// ahead-read settlement is not double-counted when the stream later replays that item.
    pub(crate) fn first_response_at(&mut self, cached: u64, is_output: bool, now_ms: u64) {
        if !self.released {
            self.released = true;
            let now_ms = now_ms.max(1);
            if let Some(activity) = &self.activity {
                // 0 is the runtime's unset stamp.
                activity.note_prefill_ended_at(
                    self.tokens,
                    self.timed,
                    is_output.then_some(cached),
                    now_ms,
                );
                if self.behind_encode {
                    activity.note_encoded_cold_start_ended_at(is_output, now_ms);
                }
            }
            for encoder in &self.cold_encoders {
                encoder.note_encoded_cold_start_ended_at(is_output, now_ms);
            }
        }
    }
}

impl Drop for PrefillTicket {
    fn drop(&mut self) {
        if !self.released {
            if let Some(activity) = &self.activity {
                activity.note_prefill_ended(self.tokens, self.timed, None);
                if self.behind_encode {
                    activity.note_encoded_cold_start_ended(false);
                }
            }
            for encoder in &self.cold_encoders {
                encoder.note_encoded_cold_start_ended(false);
            }
        }
    }
}

pub(crate) struct DispatchBooking {
    prefill: Option<PrefillTicket>,
    progress: Option<ProgressTicket>,
    ttft_from: Option<Instant>,
}

impl DispatchBooking {
    pub(crate) fn book(worker: &Arc<dyn Worker>, prompt_tokens: u64, streaming: bool) -> Self {
        Self::book_at(worker, prompt_tokens, streaming, Instant::now())
    }

    pub(crate) fn book_at(
        worker: &Arc<dyn Worker>,
        prompt_tokens: u64,
        streaming: bool,
        dispatched_at: Instant,
    ) -> Self {
        let now_ms = liveness::ms_at(dispatched_at);
        let activity = (streaming || prompt_tokens > 0)
            .then(|| worker.engine_activity())
            .flatten();
        let progress = streaming.then(|| ProgressTicket::open(activity.clone(), now_ms));
        let prefill = (prompt_tokens > 0)
            .then(|| PrefillTicket::open(activity, prompt_tokens, streaming, now_ms));
        Self {
            prefill,
            progress,
            ttft_from: streaming.then_some(dispatched_at),
        }
    }
}

/// Books and releases one streaming request's dispatch tickets on `worker` with no stream behind
/// them, for `benches/dispatch_tickets.rs`.
#[cfg(any(test, feature = "test-util"))]
pub fn dispatch_ticket_life(worker: &Arc<dyn Worker>, prompt_tokens: u64) {
    let DispatchBooking {
        mut prefill,
        progress,
        ..
    } = DispatchBooking::book(worker, prompt_tokens, true);
    let activity = worker.engine_activity();
    let output = OutputTicket::open(activity.clone());
    if let Some(ticket) = prefill.as_mut() {
        ticket.first_response_at(0, true, liveness::now_ms());
    }
    drop((output, prefill, progress, activity));
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/tracked_tests.rs"]
mod tracked_tests;

/// The ZMQ lane's adapters use the same words, and the stream-failure accounting keys its
/// `engine_error` label on it.
pub(crate) const ENGINE_ERROR_MESSAGE: &str =
    "engine finished the request with an error (see engine logs)";

fn reject_engine_error(
    item: Result<ProtoGenerateResponse, tonic::Status>,
) -> Result<ProtoGenerateResponse, tonic::Status> {
    match item {
        Ok(response) if response.engine_error() => {
            Err(tonic::Status::internal(ENGINE_ERROR_MESSAGE))
        }
        item => item,
    }
}

impl ProtoStream {
    #[must_use]
    pub(crate) fn cool_on_disconnect(self, worker: Arc<dyn Worker>) -> Self {
        let mut s = self;
        match &mut s {
            Self::Cooled(c) if c.1.is_none() => c.1 = Some(worker),
            _ => return Self::Cooled(SyncBox::new((s, Some(worker), None))),
        }
        s
    }
    pub(crate) fn restore_shm_on_first_error(mut self, shm: ShmSendGuard) -> Self {
        match &mut self {
            Self::Cooled(c) if c.2.is_none() => c.2 = Some(shm),
            _ => return Self::Cooled(SyncBox::new((self, None, Some(shm)))),
        }
        self
    }

    /// Counts this stream's responses as progress for `worker`, and `prompt_tokens` as pending
    /// prefill there until the first response.
    #[must_use]
    pub fn tracked(self, worker: Arc<dyn Worker>, prompt_tokens: u64, streaming: bool) -> Self {
        let booking = DispatchBooking::book(&worker, prompt_tokens, streaming);
        self.tracked_booked(worker, booking)
    }

    #[must_use]
    pub(crate) fn tracked_booked(self, worker: Arc<dyn Worker>, booking: DispatchBooking) -> Self {
        let DispatchBooking {
            prefill,
            progress,
            ttft_from,
        } = booking;
        let activity = progress
            .as_ref()
            .and_then(|ticket| ticket.activity.clone())
            .or_else(|| worker.engine_activity());
        let runtime = worker.runtime_state();
        Self::Tracked(SyncBox::new(TrackedStream {
            inner: self,
            worker,
            runtime,
            activity,
            prefill,
            progress,
            output: None,
            samples_success: false,
            replay: None,
            ttft_from,
            held_ttft: None,
        }))
    }

    #[must_use]
    pub(crate) fn tracked_single_booked(
        self,
        worker: Arc<dyn Worker>,
        booking: DispatchBooking,
    ) -> Self {
        let mut stream = self.tracked_booked(worker, booking);
        if let Self::Tracked(tracked) = &mut stream {
            tracked.samples_success = true;
        }
        stream
    }

    #[must_use]
    pub(crate) fn tracked_prefill_side_booked(
        self,
        worker: Arc<dyn Worker>,
        prefill: Option<PrefillTicket>,
    ) -> Self {
        let runtime = worker.runtime_state();
        let activity = worker.engine_activity();
        Self::Tracked(SyncBox::new(TrackedStream {
            inner: self,
            worker,
            runtime,
            activity,
            prefill,
            progress: None,
            output: None,
            samples_success: false,
            replay: None,
            ttft_from: None,
            held_ttft: None,
        }))
    }

    /// Breaker success is sampled at the first response, which waits for the handoff, so a side
    /// that fails at once is one failure, not a success then a failure.
    #[must_use]
    pub(crate) fn tracked_decode_side(
        self,
        worker: Arc<dyn Worker>,
        ttft_from: Option<Instant>,
    ) -> Self {
        let mut stream = self.tracked(worker, 0, false);
        if let Self::Tracked(tracked) = &mut stream {
            tracked.samples_success = true;
            tracked.ttft_from = ttft_from;
        }
        stream
    }

    /// Only a tracked stream can hold an item back; any other returns at once as if a response had
    /// come.
    pub async fn first_response_within(&mut self, deadline: Instant) -> Result<FirstItem, Elapsed> {
        tokio::time::timeout_at(deadline.into(), self.first_response()).await
    }

    /// Waits however long it takes for a tracked stream's first item; any other stream answers
    /// [`FirstItem::Response`] at once.
    pub async fn first_response(&mut self) -> FirstItem {
        if let Self::Watched(watched) = self {
            return match watched.inner.as_mut() {
                Some(inner) => Box::pin(inner.first_response()).await,
                None => FirstItem::End,
            };
        }
        let Self::Tracked(tracked) = self else {
            return FirstItem::Response;
        };
        if let Some(held) = &tracked.replay {
            return FirstItem::of(held.as_ref());
        }
        let (item, read_ahead) = if tracked.ttft_from.is_some() && tracked.inner.holds_ahead() {
            let (item, read_ahead) = tracked.inner.next_untracked_timed().await;
            tracked.book(item.as_ref());
            (item, read_ahead)
        } else if matches!(tracked.inner, Self::Tracked(_)) {
            (self.next().await, None)
        } else {
            let item = tracked.inner.next_inner(false).await;
            tracked.book(item.as_ref());
            (item, None)
        };
        let first = FirstItem::of(item.as_ref());
        if let Self::Tracked(tracked) = self {
            if let (Some(from), Some(Ok(response))) = (tracked.ttft_from, &item) {
                if response.carries_output_tokens() {
                    let read_at = read_ahead.unwrap_or_else(Instant::now);
                    if !tracked.inner.holds_ahead() {
                        tracked.ttft_from = None;
                    }
                    tracked.held_ttft = Some((from, read_at));
                }
            }
            tracked.replay = Some(item);
        }
        first
    }

    /// Only for a stream nothing tracks yet; cancel-safe: dropped before the item comes, it leaves
    /// the stream as it was.
    pub(crate) async fn first_item_ahead(
        &mut self,
    ) -> Option<&Result<ProtoGenerateResponse, tonic::Status>> {
        if !self.holds_item_ahead() {
            let first = self.next_inner(false).await;
            let read_at = Instant::now();
            let inner = std::mem::replace(self, Self::Fanout(FanoutStream::new(Vec::new())));
            *self = Self::Ahead(SyncBox::new(AheadStream {
                inner,
                first,
                read_at,
            }));
        }
        let Self::Ahead(ahead) = self else {
            return None;
        };
        ahead.first.as_ref()
    }

    pub(crate) async fn first_failure_ahead(&mut self) -> Option<tonic::Status> {
        match self.first_item_ahead().await {
            Some(Err(status)) => Some(status.clone()),
            Some(Ok(r)) if r.engine_error() => Some(tonic::Status::internal(ENGINE_ERROR_MESSAGE)),
            _ => None,
        }
    }

    pub(crate) fn ahead_response(&self) -> Option<&ProtoGenerateResponse> {
        let Self::Ahead(ahead) = self else {
            return None;
        };
        match ahead.first.as_ref() {
            Some(Ok(response)) if !response.engine_error() && !response.is_control_frame() => {
                Some(response)
            }
            _ => None,
        }
    }

    pub(crate) fn holds_item_ahead(&self) -> bool {
        matches!(self, Self::Ahead(_))
    }

    fn holds_ahead(&self) -> bool {
        match self {
            Self::Ahead(_) => true,
            Self::Fanout(fanout) => fanout.holds_ahead(),
            Self::Cooled(c) => c.0.holds_ahead(),
            _ => false,
        }
    }

    fn take_ahead(&mut self) -> Option<(FanoutItem, Instant)> {
        let Self::Ahead(ahead) = self else {
            return None;
        };
        let first = ahead.first.take();
        let read_at = ahead.read_at;
        let empty = Self::Fanout(FanoutStream::new(Vec::new()));
        *self = std::mem::replace(&mut ahead.inner, empty);
        Some((first, read_at))
    }

    /// The worker this stream was dispatched to, when it is tracked.
    pub fn worker(&self) -> Option<&Arc<dyn Worker>> {
        match self {
            Self::Tracked(tracked) => Some(&tracked.worker),
            Self::DecodeSide(side) => side.inner.worker(),
            Self::Ahead(ahead) => ahead.inner.worker(),
            Self::Watched(watched) => watched.inner.as_ref().and_then(ProtoStream::worker),
            _ => None,
        }
    }

    /// Ends this stream the moment `client`'s response body is dropped: the stream is dropped, its
    /// abort reaches the engine and its reader meets the end.
    #[must_use]
    pub fn until_client_gone(self, client: &SseSender, request_id: &str) -> Self {
        self.watched(request_id, ClientGone::of(client))
    }

    fn watched(self, request_id: &str, client_gone: ClientGone) -> Self {
        Self::Watched(SyncBox::new(WatchedStream {
            inner: Some(self),
            client_gone,
            request_id: request_id.to_string(),
        }))
    }

    /// This stream as a disaggregated request's decode side: its responses carry `prefill`'s
    /// prefix-cache hit instead of their own (see [`PrefillCachedTokens`]).
    #[must_use]
    pub fn decode_side(self, prefill: PrefillCachedTokens) -> Self {
        if prefill.is_empty() {
            return self;
        }
        Self::DecodeSide(SyncBox::new(DecodeStream {
            inner: self,
            prefill,
        }))
    }

    #[inline]
    pub(crate) fn report_through(&mut self, end: RequestEnd) {
        if !end.is_empty() {
            self.put_report_layer(end, None);
        }
    }

    #[inline]
    pub(crate) fn report_pair_through(prefill: &mut Self, decode: &mut Self, end: RequestEnd) {
        if !end.is_empty() {
            Self::put_pair_layers(prefill, decode, end, None);
        }
    }

    #[inline(never)]
    pub(crate) fn put_pair_layers(
        prefill: &mut Self,
        decode: &mut Self,
        end: RequestEnd,
        among: Option<Arc<SharedEnd>>,
    ) {
        let of_decode = CountedEnd::for_decode(end);
        let mut noted = None;
        if !matches!(decode, Self::DecodeSide(_)) {
            let cell = Arc::new(AtomicU32::new(0));
            noted = Some(Arc::clone(&cell));
            // The prefill's first: an item it held is noted ahead of an end
            // the decode's layer meets where it is put.
            prefill.put_layer(CountedEnd::for_prefill(), None, Some(cell));
        }
        decode.put_layer(of_decode, among, noted);
    }

    /// The layer must be put before a reader watches the stream: over a watch it would read a
    /// client's leaving as the worker's end.
    #[inline(never)]
    pub(crate) fn put_report_layer(&mut self, end: RequestEnd, among: Option<Arc<SharedEnd>>) {
        self.put_layer(CountedEnd::for_single(end), among, None);
    }

    #[inline]
    fn put_layer(
        &mut self,
        mut end: CountedEnd,
        among: Option<Arc<SharedEnd>>,
        noted: Option<Arc<AtomicU32>>,
    ) {
        debug_assert!(
            !matches!(self, Self::Watched(_)),
            "the layer is put before the stream is watched"
        );
        let over = match self {
            Self::DecodeSide(side) => {
                end.attach_decode_prefill(&side.prefill);
                &mut side.inner
            }
            stream => stream,
        };
        let (over, held) = match over {
            Self::Tracked(tracked) => {
                let TrackedStream {
                    inner,
                    replay,
                    ttft_from,
                    held_ttft,
                    ..
                } = &mut **tracked;
                end.attach_ttft(ttft_from, held_ttft.as_ref());
                (inner, replay.as_ref())
            }
            stream => (stream, None),
        };
        // Nothing unwinds between the take and the write that follows it.
        let empty = Self::Fanout(FanoutStream::new(Vec::new()));
        let inner = std::mem::replace(over, empty);
        let mut layer = SyncBox::new(ReportedStream {
            inner,
            end,
            among,
            noted,
        });
        if let Some(held) = held {
            let more_ahead = layer.inner.holds_ahead();
            layer.met(held.as_ref(), None, more_ahead);
        }
        *over = Self::Reported(layer);
    }

    /// Reports the worker's 200 with `counted`'s (whole prompt, output, cached) in place of the
    /// frames' counts, but for a pair's cached count, which stays its prefill's; then drops the
    /// stream un-marked, which aborts the engine's tail.
    #[inline]
    pub(crate) fn abort_past_stop(mut self, counted: impl Fn() -> (u32, u32, u32)) {
        let plain = self.has_only_watch_and_tracking()
            || matches!(
                &self,
                Self::DecodeSide(side) if side.inner.has_only_watch_and_tracking()
            );
        if !plain {
            self.tell_stop(&counted);
        }
    }

    #[inline]
    fn has_only_watch_and_tracking(&self) -> bool {
        let Self::Watched(watched) = self else {
            return false;
        };
        matches!(&watched.inner, Some(Self::Tracked(tracked)) if tracked.inner.has_no_layer())
    }

    #[inline(never)]
    fn tell_stop(&mut self, counted: &dyn Fn() -> (u32, u32, u32)) {
        if let Some(reported) = self.reported() {
            let (tokens_in, tokens_out, tokens_cached) = counted();
            reported.override_for_stop(tokens_in, tokens_out, tokens_cached);
        }
    }

    /// A form added to the stream counts as layered until it is named here.
    #[inline]
    fn has_no_layer(&self) -> bool {
        if let Self::Cooled(c) = self {
            return c.0.has_no_layer();
        }
        matches!(
            self,
            Self::Sglang(_)
                | Self::Vllm(_)
                | Self::Trtllm(_)
                | Self::Mlx(_)
                | Self::TokenSpeed(_)
                | Self::Zmq(_)
                | Self::Fanout(_)
        )
    }

    fn reported(&mut self) -> Option<&mut ReportedStream> {
        match self {
            Self::Reported(reported) => Some(reported),
            Self::Tracked(tracked) => tracked.inner.reported(),
            Self::DecodeSide(side) => side.inner.reported(),
            Self::Ahead(ahead) => ahead.inner.reported(),
            Self::Watched(watched) => watched.inner.as_mut()?.reported(),
            Self::Cooled(c) => c.0.reported(),
            Self::Sglang(_)
            | Self::Vllm(_)
            | Self::Trtllm(_)
            | Self::Mlx(_)
            | Self::TokenSpeed(_)
            | Self::Zmq(_)
            | Self::Fanout(_) => None,
        }
    }

    /// Whether the stream ended because the client left (see [`Self::until_client_gone`]), so the
    /// generation did not complete.
    pub fn client_left(&self) -> bool {
        match self {
            Self::Watched(watched) => watched.inner.is_none(),
            Self::DecodeSide(side) => side.inner.client_left(),
            _ => false,
        }
    }

    #[inline]
    fn restamp(&self, item: &mut Option<Result<ProtoGenerateResponse, tonic::Status>>) {
        if let (Self::DecodeSide(side), Some(Ok(response))) = (self, item) {
            response.restamp_cached_tokens(&side.prefill);
        }
    }

    pub async fn next(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        let stream = match &mut *self {
            Self::DecodeSide(side) => &mut side.inner,
            stream => stream,
        };
        let Self::Watched(watched) = stream else {
            let mut item = stream.next_unwatched().await;
            self.restamp(&mut item);
            return item;
        };
        let WatchedStream {
            inner, client_gone, ..
        } = &mut **watched;
        let stream = inner.as_mut()?;
        let item = {
            let mut next = std::pin::pin!(stream.next_unwatched());
            std::future::poll_fn(|cx| client_gone.poll_read(cx, |cx| next.as_mut().poll(cx))).await
        };
        match item {
            Some(mut item) => {
                self.restamp(&mut item);
                item
            }
            None => {
                watched.client_left();
                None
            }
        }
    }

    async fn next_unwatched(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        if let Self::Watched(_) = self {
            return Box::pin(self.next()).await;
        }
        if let Self::DecodeSide(side) = self {
            let item = if matches!(side.inner, Self::Tracked(_) | Self::DecodeSide(_)) {
                Box::pin(side.inner.next()).await
            } else {
                side.inner.next_untracked().await
            };
            return item.map(|result| {
                result.map(|mut response| {
                    response.restamp_cached_tokens(&side.prefill);
                    response
                })
            });
        }
        let Self::Tracked(tracked) = self else {
            return self.next_untracked().await;
        };
        if let Some(item) = tracked.replay.take() {
            if let (Some((from, read_at)), Self::Reported(layer)) =
                (tracked.held_ttft.take(), &mut tracked.inner)
            {
                let more_ahead = layer.inner.holds_ahead();
                layer.first_token(from, read_at, more_ahead);
            }
            return item.map(reject_engine_error);
        }
        let item = if matches!(tracked.inner, Self::Tracked(_)) {
            Box::pin(tracked.inner.next()).await
        } else {
            tracked.inner.next_untracked().await
        };
        tracked.book(item.as_ref());
        item
    }

    async fn next_untracked_timed(
        &mut self,
    ) -> (
        Option<Result<ProtoGenerateResponse, tonic::Status>>,
        Option<Instant>,
    ) {
        if let Some((first, read_at)) = self.take_ahead() {
            return (first, Some(read_at));
        }
        match self {
            Self::Fanout(fanout) => fanout.next_timed().await,
            _ => (self.next_unreported(false).await, None),
        }
    }

    async fn next_timed_child(&mut self) -> (FanoutItem, Option<Instant>) {
        if let Some((first, read_at)) = self.take_ahead() {
            return (first, Some(read_at));
        }
        match self {
            Self::Fanout(fanout) => fanout.next_timed().await,
            _ => (self.next_inner(false).await, None),
        }
    }

    async fn next_untracked(&mut self) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        self.next_inner(true).await
    }

    async fn next_inner(&mut self, reject: bool) -> FanoutItem {
        let Self::Reported(reported) = self else {
            return self.next_unreported(reject).await;
        };
        let (item, read_ahead, more_ahead) =
            if reported.awaiting_ttft() && reported.inner.holds_ahead() {
                let (item, read_ahead) = reported.inner.next_untracked_timed().await;
                (item, read_ahead, reported.inner.holds_ahead())
            } else {
                let item = reported.inner.next_unreported(false).await;
                (item, None, false)
            };
        reported.met(item.as_ref(), read_ahead, more_ahead);
        item.map(reject_engine_error)
    }

    async fn next_unreported(&mut self, reject: bool) -> FanoutItem {
        match self {
            Self::Tracked(t) if !reject => {
                if let Some(item) = t.replay.take() {
                    return item;
                }
                let item = t.inner.next_cooled(false).await;
                t.book(item.as_ref());
                item
            }
            _ => self.next_cooled(reject).await,
        }
    }

    async fn next_cooled(&mut self, reject: bool) -> FanoutItem {
        let (stream, cooled, shm) = match self {
            Self::Cooled(c) => {
                let (inner, worker, shm) = &mut **c;
                (inner, Some(worker), Some(shm))
            }
            other => (other, None, None),
        };
        let item = stream.next_uncooled(reject).await;
        if let Some(shm) = shm.and_then(Option::take) {
            shm.on_first_item(&item);
        }
        if let (Some(slot), Some(Err(s))) = (cooled, &item) {
            if let Some((cause, w)) = s.connection_failure().and_then(|k| Some((k, slot.take()?))) {
                liveness::on_request_transport_failure(&w, cause);
            }
        }
        item
    }

    async fn next_uncooled(&mut self, reject: bool) -> FanoutItem {
        let item = match self {
            Self::Sglang(stream) => stream
                .next()
                .await
                .map(|result| result.map(ProtoGenerateResponse::Sglang)),
            Self::Vllm(stream) => stream
                .next()
                .await
                .map(|result| result.map(ProtoGenerateResponse::Vllm)),
            Self::Trtllm(stream) => stream
                .next()
                .await
                .map(|result| result.map(ProtoGenerateResponse::Trtllm)),
            Self::Mlx(stream) => stream
                .next()
                .await
                .map(|result| result.map(ProtoGenerateResponse::Mlx)),
            Self::TokenSpeed(stream) => stream
                .next()
                .await
                .map(|result| result.map(ProtoGenerateResponse::TokenSpeed)),
            // Every ZMQ engine, TokenSpeed included, emits vllm-shaped responses, so key engine
            // logic on the worker's `runtime_type()`, never on the response variant.
            Self::Zmq(stream) => stream
                .next()
                .await
                .map(|result| result.map(|r| ProtoGenerateResponse::Vllm(Box::new(r)))),
            Self::Fanout(stream) => stream.next_timed().await.0,
            Self::Tracked(t) if !reject => {
                if let Some(item) = t.replay.take() {
                    return item;
                }
                let item = Box::pin(t.inner.next_inner(false)).await;
                t.book(item.as_ref());
                return item;
            }
            Self::Tracked(_) | Self::Watched(_) => return Box::pin(self.next()).await,
            Self::DecodeSide(side) if !reject => {
                let mut item = Box::pin(side.inner.next_inner(false)).await;
                if let Some(Ok(r)) = &mut item {
                    r.restamp_cached_tokens(&side.prefill);
                }
                return item;
            }
            Self::DecodeSide(_) => return Box::pin(self.next()).await,
            Self::Ahead(ahead) => {
                let first = ahead.first.take();
                let empty = Self::Fanout(FanoutStream::new(Vec::new()));
                *self = std::mem::replace(&mut ahead.inner, empty);
                first
            }
            Self::Reported(_) | Self::Cooled(_) => return Box::pin(self.next_inner(reject)).await,
        };
        if reject {
            item.map(reject_engine_error)
        } else {
            item
        }
    }

    /// Pulls the next item, counting raw frames (including `finish_reason="error"` completions)
    /// into `counts` before converting engine-error completions into `Status`.
    pub(crate) async fn next_counted(
        &mut self,
        counts: &mut CountedEnd,
    ) -> Option<Result<ProtoGenerateResponse, tonic::Status>> {
        let item = self.next_inner(false).await?;
        if let Ok(r) = &item {
            if let Some(f) = r.frame_counts() {
                counts.record_frame(f, r.engine_error());
            }
        }
        Some(reject_engine_error(item))
    }

    /// Marks the stream completed, so that dropping it sends the engine no abort (a ZMQ stream
    /// ignores this).
    pub fn mark_completed(&mut self) {
        match self {
            Self::Sglang(stream) => stream.mark_completed(),
            Self::Vllm(stream) => stream.mark_completed(),
            Self::Trtllm(stream) => stream.mark_completed(),
            Self::Mlx(stream) => stream.mark_completed(),
            Self::TokenSpeed(stream) => stream.mark_completed(),
            Self::Zmq(stream) => stream.mark_completed(),
            Self::Fanout(stream) => stream.mark_completed(),
            Self::Tracked(stream) => stream.inner.mark_completed(),
            Self::DecodeSide(side) => side.inner.mark_completed(),
            Self::Ahead(ahead) => ahead.inner.mark_completed(),
            Self::Watched(watched) => {
                if let Some(inner) = watched.inner.as_mut() {
                    inner.mark_completed();
                }
            }
            Self::Reported(reported) => reported.inner.mark_completed(),
            Self::Cooled(c) => c.0.mark_completed(),
        }
    }

    /// Polled at or past `deadline`, the stream ends with the deadline's status and its abort
    /// reaches the engine at once; a ZMQ stream is left as it is.
    pub fn apply_deadline(&mut self, deadline: RequestDeadline) {
        match self {
            Self::Sglang(stream) => stream.set_deadline(deadline),
            Self::Vllm(stream) => stream.set_deadline(deadline),
            Self::Trtllm(stream) => stream.set_deadline(deadline),
            Self::Mlx(stream) => stream.set_deadline(deadline),
            Self::TokenSpeed(stream) => stream.set_deadline(deadline),
            Self::Zmq(_) => {}
            Self::Fanout(stream) => stream.apply_deadline(deadline),
            Self::Tracked(stream) => stream.inner.apply_deadline(deadline),
            Self::DecodeSide(side) => side.inner.apply_deadline(deadline),
            Self::Ahead(ahead) => ahead.inner.apply_deadline(deadline),
            Self::Watched(watched) => {
                if let Some(inner) = watched.inner.as_mut() {
                    inner.apply_deadline(deadline);
                }
            }
            Self::Reported(reported) => reported.inner.apply_deadline(deadline),
            Self::Cooled(c) => c.0.apply_deadline(deadline),
        }
    }

    /// Keeps `held` alive until the stream ends and any abort-on-drop cleanup task finishes.
    /// `Zmq`, `Fanout`, and an already-closed `Watched` stream drop `held` immediately.
    pub fn hold(&mut self, held: Box<dyn std::any::Any + Send + Sync>) {
        match self {
            Self::Sglang(s) => s.hold(held),
            Self::Vllm(s) => s.hold(held),
            Self::Trtllm(s) => s.hold(held),
            Self::Mlx(s) => s.hold(held),
            Self::TokenSpeed(s) => s.hold(held),
            Self::Tracked(s) => s.inner.hold(held),
            Self::DecodeSide(s) => s.inner.hold(held),
            Self::Ahead(s) => s.inner.hold(held),
            Self::Reported(s) => s.inner.hold(held),
            Self::Cooled(c) => c.0.hold(held),
            Self::Watched(w) => {
                if let Some(inner) = w.inner.as_mut() {
                    inner.hold(held);
                }
            }
            Self::Zmq(_) | Self::Fanout(_) => {}
        }
    }

    /// Aborting a decode request while it still receives the KV handoff can tear down the transfer
    /// mid-write; the first response proves the handoff completed.
    #[must_use]
    pub fn defer_abort_until_first_item(self) -> Self {
        self.defer_abort_within(DEFERRED_ABORT_MAX_WAIT)
    }

    /// [`Self::defer_abort_until_first_item`], the wait for the first response bounded by `bound`
    /// where that is shorter than [`DEFERRED_ABORT_MAX_WAIT`].
    #[must_use]
    pub fn defer_abort_within(self, bound: Duration) -> Self {
        match self {
            Self::Sglang(stream) => Self::Sglang(stream.defer_abort_within(bound)),
            Self::Vllm(stream) => Self::Vllm(stream.defer_abort_within(bound)),
            Self::Trtllm(stream) => Self::Trtllm(stream.defer_abort_within(bound)),
            Self::Mlx(stream) => Self::Mlx(stream.defer_abort_within(bound)),
            Self::TokenSpeed(stream) => Self::TokenSpeed(stream.defer_abort_within(bound)),
            Self::Zmq(stream) => Self::Zmq(stream),
            Self::Fanout(stream) => Self::Fanout(stream.defer_abort_within(bound)),
            Self::Tracked(stream) => {
                let TrackedStream {
                    inner,
                    worker,
                    runtime,
                    activity,
                    prefill,
                    progress,
                    output,
                    samples_success,
                    replay,
                    ttft_from,
                    held_ttft,
                } = stream.into_inner();
                Self::Tracked(SyncBox::new(TrackedStream {
                    inner: inner.defer_abort_within(bound),
                    worker,
                    runtime,
                    activity,
                    prefill,
                    progress,
                    output,
                    samples_success,
                    replay,
                    ttft_from,
                    held_ttft,
                }))
            }
            Self::DecodeSide(side) => {
                let DecodeStream { inner, prefill } = side.into_inner();
                Self::DecodeSide(SyncBox::new(DecodeStream {
                    inner: inner.defer_abort_within(bound),
                    prefill,
                }))
            }
            Self::Ahead(ahead) => {
                let AheadStream {
                    inner,
                    first,
                    read_at,
                } = ahead.into_inner();
                Self::Ahead(SyncBox::new(AheadStream {
                    inner: inner.defer_abort_within(bound),
                    first,
                    read_at,
                }))
            }
            Self::Watched(watched) => {
                let WatchedStream {
                    inner,
                    client_gone,
                    request_id,
                } = watched.into_inner();
                Self::Watched(SyncBox::new(WatchedStream {
                    inner: inner.map(|inner| inner.defer_abort_within(bound)),
                    client_gone,
                    request_id,
                }))
            }
            Self::Reported(mut reported) => {
                let empty = Self::Fanout(FanoutStream::new(Vec::new()));
                let inner = std::mem::replace(&mut reported.inner, empty);
                reported.inner = inner.defer_abort_within(bound);
                Self::Reported(reported)
            }
            Self::Cooled(c) => {
                let (inner, worker, shm) = c.into_inner();
                Self::Cooled(SyncBox::new((inner.defer_abort_within(bound), worker, shm)))
            }
        }
    }
}

impl FanoutChild for ProtoStream {
    fn next_item(&mut self) -> impl Future<Output = FanoutItem> + Send {
        self.next()
    }

    fn mark_completed(&mut self) {
        Self::mark_completed(self);
    }

    fn defer_abort_within(self, bound: Duration) -> Self {
        Self::defer_abort_within(self, bound)
    }

    fn apply_deadline(&mut self, deadline: RequestDeadline) {
        Self::apply_deadline(self, deadline);
    }

    fn worker(&self) -> Option<&Arc<dyn Worker>> {
        ProtoStream::worker(self)
    }
}

/// What a fan-out needs from a child stream.
pub trait FanoutChild: Send + Sync + 'static {
    /// The child's next response, or `None` once it has ended.
    fn next_item(&mut self) -> impl Future<Output = FanoutItem> + Send;

    /// Mark the child completed so dropping it sends no abort.
    fn mark_completed(&mut self);

    /// Defer the child's abort-on-drop until its first response, the wait bounded by `bound` where
    /// that is shorter than [`DEFERRED_ABORT_MAX_WAIT`].
    #[must_use]
    fn defer_abort_within(self, bound: Duration) -> Self;

    /// Bound the child by the request's `deadline`, in place (see [`ProtoStream::apply_deadline`]);
    /// a child with no transport stream under it is left as it is.
    fn apply_deadline(&mut self, _deadline: RequestDeadline) {}

    /// The one worker the child was dispatched to, when it is tracked; a fan-out over several
    /// workers answers `None`.
    fn worker(&self) -> Option<&Arc<dyn Worker>> {
        None
    }
}

/// One side of an n>1 request fanned out over prefill-decode pairs, read as one stream with one
/// child per sample.
pub struct FanoutStream<C = ProtoStream> {
    children: Vec<Option<SyncBox<C>>>,
    cursor: usize,
}

#[cfg(test)]
impl<C: FanoutChild> FanoutChild for FanoutStream<C> {
    fn next_item(&mut self) -> impl Future<Output = FanoutItem> + Send {
        self.next()
    }

    fn mark_completed(&mut self) {
        Self::mark_completed(self);
    }

    fn defer_abort_within(self, bound: Duration) -> Self {
        Self::defer_abort_within(self, bound)
    }
}

type FanoutItem = Option<Result<ProtoGenerateResponse, tonic::Status>>;
type FanoutPoll<'a, T = ()> = Pin<Box<dyn Future<Output = (usize, FanoutItem, T)> + Send + 'a>>;
type TimedFanoutFuture<'a> =
    Pin<Box<dyn Future<Output = (FanoutItem, Option<Instant>)> + Send + 'a>>;

impl<C: FanoutChild> FanoutStream<C> {
    pub fn new(children: Vec<C>) -> Self {
        Self {
            children: children
                .into_iter()
                .map(|c| Some(SyncBox::new(c)))
                .collect(),
            cursor: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn open_children(&self) -> usize {
        self.children.iter().flatten().count()
    }

    /// Next response from any open child, stamped with that child's index.
    pub async fn next(&mut self) -> FanoutItem {
        self.next_by(|position, child| {
            Box::pin(async move { (position, child.next_item().await, ()) })
        })
        .await
        .0
    }

    async fn next_by<T: Default + Send>(
        &mut self,
        mut poll_child: impl for<'a> FnMut(usize, &'a mut C) -> FanoutPoll<'a, T>,
    ) -> (FanoutItem, T) {
        loop {
            let len = self.children.len();
            if len == 0 {
                return (None, T::default());
            }
            let start = self.cursor % len;
            self.cursor = (start + 1) % len;
            let skip = self.children[..start].iter().flatten().count();
            let mut polls: Vec<FanoutPoll<'_, T>> = self
                .children
                .iter_mut()
                .enumerate()
                .filter_map(|(position, child)| {
                    child.as_mut().map(|child| poll_child(position, child))
                })
                .collect();
            if polls.is_empty() {
                return (None, T::default());
            }
            let rotate = skip % polls.len();
            polls.rotate_left(rotate);
            let ((position, item, meta), _, _) = select_all(polls).await;
            match item {
                Some(Ok(mut response)) => {
                    response.set_index(u32::try_from(position).unwrap_or(u32::MAX));
                    return (Some(Ok(response)), meta);
                }
                Some(Err(status)) => return (Some(Err(status)), meta),
                None => self.children[position] = None,
            }
        }
    }

    /// Mark every open child completed.
    pub fn mark_completed(&mut self) {
        for child in self.children.iter_mut().flatten() {
            child.mark_completed();
        }
    }

    /// Defer every open child's abort-on-drop until its first response, each child's wait bounded
    /// by `bound`.
    #[must_use]
    pub fn defer_abort_within(self, bound: Duration) -> Self {
        Self {
            children: self
                .children
                .into_iter()
                .map(|child| {
                    child.map(|child| SyncBox::new(child.into_inner().defer_abort_within(bound)))
                })
                .collect(),
            cursor: self.cursor,
        }
    }

    /// Bound every open child by the request's `deadline`, in place.
    pub fn apply_deadline(&mut self, deadline: RequestDeadline) {
        for child in self.children.iter_mut().flatten() {
            child.apply_deadline(deadline);
        }
    }
}

impl FanoutStream {
    fn holds_ahead(&self) -> bool {
        self.children
            .iter()
            .flatten()
            .any(|child| child.holds_ahead())
    }

    fn next_timed(&mut self) -> TimedFanoutFuture<'_> {
        Box::pin(self.next_by(|position, child| {
            Box::pin(async move {
                let (item, read_at) = child.next_timed_child().await;
                (position, item, read_at)
            })
        }))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/fanout_tests.rs"]
mod fanout_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/engine_error_tests.rs"]
mod engine_error_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/watched_tests.rs"]
mod watched_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/token_tests.rs"]
mod token_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/input_logprob_tests.rs"]
mod input_logprob_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/output_logprob_tests.rs"]
mod output_logprob_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/wire_field_tests.rs"]
mod wire_field_tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/proto_wrapper/first_response_tests.rs"]
mod first_response_tests;
