//! For classify requests, expect one vector of logits per input from the embed backend, in order.

use std::collections::HashMap;

use async_trait::async_trait;
use axum::response::Response;
use openai_protocol::{
    classify::{ClassifyData, ClassifyResponse},
    common::UsageInfo,
};
use tracing::error;

use crate::routers::{
    error,
    grpc::{
        common::stages::ProcessStage,
        context::{
            wrong_response_spec, DispatchContext, ExecutionResult, FinalResponse, WorkerSelection,
        },
        spec::ResponseSpec,
    },
};

pub(crate) struct ClassifyResponseProcessingStage;

impl ClassifyResponseProcessingStage {
    pub fn new() -> Self {
        Self
    }

    fn softmax(logits: &[f32]) -> Vec<f32> {
        if logits.is_empty() {
            return vec![];
        }

        // Subtract the maximum before exponentiation for numerical stability.
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let exp_vals: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();

        let sum: f32 = exp_vals.iter().sum();

        if sum == 0.0 {
            // Fall back to uniform probabilities to avoid division by zero.
            let n = exp_vals.len();
            return vec![1.0 / n as f32; n];
        }

        exp_vals.iter().map(|&x| x / sum).collect()
    }

    /// `max_by` keeps the last maximum. Reverse the scan so the first class wins ties.
    fn argmax(probs: &[f32]) -> u32 {
        probs
            .iter()
            .enumerate()
            .rev()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0)
    }

    /// Fall back to `LABEL_N` when the mapping or the class entry is missing.
    fn get_label(id2label: Option<&HashMap<u32, String>>, class_idx: u32) -> String {
        id2label
            .and_then(|id2label| id2label.get(&class_idx))
            .cloned()
            .unwrap_or_else(|| format!("LABEL_{class_idx}"))
    }

    /// Borrow the primary model card's `id2label` once per batch, using the prefill worker for
    /// disaggregated requests. No worker or primary card means no mapping.
    fn id2label_from_context(ctx: &DispatchContext) -> Option<&HashMap<u32, String>> {
        let worker = match ctx.workers.as_ref()? {
            WorkerSelection::Single { worker } => worker.worker(),
            WorkerSelection::Disaggregated { prefill, .. } => prefill,
        };

        worker
            .metadata()
            .spec
            .models
            .primary()
            .map(|model| &model.id2label)
    }
}

#[async_trait]
impl ProcessStage for ClassifyResponseProcessingStage {
    async fn process(
        &self,
        ctx: &mut DispatchContext,
        spec: ResponseSpec,
    ) -> Result<Option<Response>, Response> {
        if !matches!(spec, ResponseSpec::Classify) {
            return Err(wrong_response_spec(
                "ClassifyResponseProcessingStage::process",
            ));
        }

        let execution_result = ctx.response.execution_result.take().ok_or_else(|| {
            error!(
                function = "ClassifyResponseProcessingStage::process",
                "Execution result missing"
            );
            error::internal_error("execution_result_missing", "Execution result missing")
        })?;

        let ExecutionResult::Embedding { responses } = execution_result else {
            error!(
                function = "ClassifyResponseProcessingStage::process",
                "Invalid execution result: expected Embedding"
            );
            return Err(error::internal_error(
                "invalid_execution_result",
                "Expected Embedding result for classify",
            ));
        };

        let id2label = Self::id2label_from_context(ctx);

        let mut prompt_tokens = 0u32;
        let mut data = Vec::with_capacity(responses.len());
        for (index, proto_response) in responses.iter().enumerate() {
            let logits = proto_response.embedding();
            if logits.is_empty() {
                error!(
                    function = "ClassifyResponseProcessingStage::process",
                    index, "Empty logits received from scheduler"
                );
                return Err(error::internal_error(
                    "empty_logits",
                    "Empty logits received from scheduler",
                ));
            }
            let probs = Self::softmax(logits);
            let predicted_class = Self::argmax(&probs);
            let label = Self::get_label(id2label, predicted_class);
            prompt_tokens = prompt_tokens.saturating_add(proto_response.prompt_tokens());
            data.push(ClassifyData {
                index: index as u32,
                label,
                num_classes: probs.len() as u32,
                probs,
            });
        }

        let dispatch = ctx.dispatch.take().ok_or_else(|| {
            error!(
                function = "ClassifyResponseProcessingStage::process",
                "Dispatch metadata missing"
            );
            error::internal_error("dispatch_missing", "Dispatch metadata missing")
        })?;

        let usage = UsageInfo {
            prompt_tokens,
            total_tokens: prompt_tokens,
            completion_tokens: 0,
            prompt_tokens_details: None,
            reasoning_tokens: None,
        };

        let response = ClassifyResponse::new(
            dispatch.request_id,
            dispatch.model,
            dispatch.created,
            data,
            usage,
        );

        ctx.response.final_response = Some(FinalResponse::Classify(response));

        Ok(None)
    }

    fn name(&self) -> &'static str {
        "ClassifyResponseProcessing"
    }
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/classify/response_processing/tests.rs"]
mod tests;
