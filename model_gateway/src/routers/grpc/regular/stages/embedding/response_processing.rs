use async_trait::async_trait;
use axum::response::Response;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use openai_protocol::{
    common::UsageInfo,
    embedding::{Embedding, EmbeddingObject, EmbeddingResponse},
};
use tracing::error;

use crate::routers::{
    error,
    grpc::{
        common::stages::ProcessStage,
        context::{wrong_response_spec, DispatchContext, ExecutionResult, FinalResponse},
        proto_wrapper::ProtoEmbedComplete,
        spec::{EmbeddingResponseSpec, ResponseSpec},
    },
};

pub(crate) struct EmbeddingResponseProcessingStage;

impl EmbeddingResponseProcessingStage {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl ProcessStage for EmbeddingResponseProcessingStage {
    async fn process(
        &self,
        ctx: &mut DispatchContext,
        spec: ResponseSpec,
    ) -> Result<Option<Response>, Response> {
        let ResponseSpec::Embedding(EmbeddingResponseSpec { base64 }) = spec else {
            return Err(wrong_response_spec(
                "EmbeddingResponseProcessingStage::process",
            ));
        };

        let execution_result = ctx.response.execution_result.take().ok_or_else(|| {
            error!(
                function = "EmbeddingResponseProcessingStage::process",
                "Execution result missing"
            );
            error::internal_error("execution_result_missing", "Execution result missing")
        })?;

        let ExecutionResult::Embedding { responses } = execution_result else {
            error!(
                function = "EmbeddingResponseProcessingStage::process",
                "Invalid execution result: expected Embedding"
            );
            return Err(error::internal_error(
                "invalid_execution_result",
                "Expected Embedding result",
            ));
        };

        let dispatch = ctx.dispatch.take().ok_or_else(|| {
            error!(
                function = "EmbeddingResponseProcessingStage::convert_response",
                "Dispatch metadata missing in context"
            );
            error::internal_error("dispatch_missing", "Dispatch metadata missing")
        })?;

        // The engine's wire carries floats whatever the request said, so the gateway encodes base64
        // here.
        ctx.response.final_response = Some(FinalResponse::Embedding(embedding_response(
            dispatch.model,
            &responses,
            base64,
        )));

        Ok(None)
    }

    fn name(&self) -> &'static str {
        "EmbeddingResponseProcessing"
    }
}

/// 48 values are 192 bytes, a multiple of three, so every part but the last encodes with no padding
/// and the parts join into the encoding of the whole vector.
const BASE64_VALUES_A_PART: usize = 48;

/// The public API's `base64` encoding: the base64 of the vector's little-endian f32 bytes, four per
/// value, in order.
fn base64_of(vector: &[f32]) -> String {
    let mut bytes = [0u8; BASE64_VALUES_A_PART * 4];
    if vector.len() <= BASE64_VALUES_A_PART {
        return BASE64_STANDARD.encode(le_bytes_of(vector, &mut bytes));
    }
    let mut text = String::with_capacity((vector.len() * 4).div_ceil(3) * 4);
    for part in vector.chunks(BASE64_VALUES_A_PART) {
        BASE64_STANDARD.encode_string(le_bytes_of(part, &mut bytes), &mut text);
    }
    text
}

fn le_bytes_of<'a>(part: &[f32], bytes: &'a mut [u8; BASE64_VALUES_A_PART * 4]) -> &'a [u8] {
    for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(part) {
        *slot = value.to_le_bytes();
    }
    &bytes[..part.len() * 4]
}

fn embedding_response(
    model: String,
    responses: &[ProtoEmbedComplete],
    base64: bool,
) -> EmbeddingResponse {
    let mut prompt_tokens = 0u32;
    let data = responses
        .iter()
        .enumerate()
        .map(|(index, proto)| {
            prompt_tokens = prompt_tokens.saturating_add(proto.prompt_tokens());
            let embedding = if base64 {
                Embedding::Base64(base64_of(proto.embedding()))
            } else {
                Embedding::Floats(proto.embedding().to_vec())
            };
            EmbeddingObject {
                object: "embedding".to_string(),
                embedding,
                index: index as u32,
            }
        })
        .collect();
    EmbeddingResponse {
        object: "list".to_string(),
        data,
        model,
        usage: UsageInfo {
            prompt_tokens,
            total_tokens: prompt_tokens,
            completion_tokens: 0,
            prompt_tokens_details: None,
            reasoning_tokens: None,
        },
    }
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/embedding/response_processing/tests.rs"]
mod tests;
