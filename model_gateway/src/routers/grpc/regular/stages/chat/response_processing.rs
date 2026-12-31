use std::sync::Arc;

use axum::response::Response;

use crate::{
    observability::metrics::metrics_labels,
    routers::grpc::{
        common::stages::RateLimitCell,
        context::{stage_output, wrong_response_spec, DispatchContext, FinalResponse},
        regular::{processor, streaming},
        spec::ResponseSpec,
        utils::StreamSource,
    },
};

const FUNCTION: &str = "ChatResponseProcessingStage::process";

pub(crate) struct ChatResponseProcessingStage {
    processor: processor::ResponseProcessor,
    streaming_processor: Arc<streaming::StreamingProcessor>,
}

impl ChatResponseProcessingStage {
    pub fn new(
        processor: processor::ResponseProcessor,
        streaming_processor: Arc<streaming::StreamingProcessor>,
    ) -> Self {
        Self {
            processor,
            streaming_processor,
        }
    }
}

impl ChatResponseProcessingStage {
    pub(crate) async fn process_result(
        &self,
        ctx: &mut DispatchContext,
        spec: ResponseSpec,
    ) -> Result<Option<Response>, Response> {
        let ResponseSpec::Chat(mut chat_request) = spec else {
            return Err(wrong_response_spec(FUNCTION));
        };

        let is_streaming = ctx.streaming;

        let execution_result = stage_output(ctx.response.execution_result.take(), FUNCTION)?;

        let dispatch = stage_output(ctx.dispatch.take(), FUNCTION)?;

        let tokenizer = stage_output(ctx.tokenizer_arc(), FUNCTION)?;

        if is_streaming {
            let skip_special_tokens = ctx
                .response
                .skip_special_tokens
                .unwrap_or(chat_request.skip_special_tokens);

            let reservation = RateLimitCell::stream_reservation(ctx.rate_limit_cell.as_deref());

            let endpoint = if chat_request.from_responses {
                metrics_labels::ENDPOINT_RESPONSES
            } else {
                metrics_labels::ENDPOINT_CHAT
            };
            let source = StreamSource::new(ctx.workers.as_ref(), &dispatch, endpoint);
            chat_request.prompt_text = ctx.response.prompt_text.take();
            let response = self
                .streaming_processor
                .clone()
                .process_streaming_response(
                    execution_result,
                    *chat_request,
                    dispatch,
                    tokenizer,
                    skip_special_tokens,
                    reservation,
                    ctx.load_guards.take(),
                    source,
                )
                .await;

            return Ok(Some(response));
        }

        let request_logprobs = chat_request.logprobs;

        let stop_decoder = stage_output(ctx.response.stop_decoder.as_mut(), FUNCTION)?;

        let (mut response, counts) = self
            .processor
            .process_non_streaming_chat_response(
                execution_result,
                *chat_request,
                dispatch,
                tokenizer,
                stop_decoder,
                request_logprobs,
            )
            .await?;
        response.prompt_text = ctx.response.prompt_text.take();

        ctx.response.final_response = Some(FinalResponse::Chat(response));
        ctx.response.engine_counts = Some(counts);

        Ok(None)
    }
}
