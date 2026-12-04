use async_trait::async_trait;
use axum::response::Response;

use super::scoring::prepare_decisions;
use crate::routers::{
    error,
    grpc::{
        common::stages::PipelineStage,
        context::{PreparationOutput, RequestContext, RequestType},
        regular::symphony,
        utils,
    },
};

pub(crate) struct DecisionsPreparationStage;

#[async_trait]
impl PipelineStage for DecisionsPreparationStage {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let RequestType::Decisions(request) = &ctx.input.request_type else {
            return Err(error::internal_error(
                "invalid_request_type",
                "Expected Decisions request",
            ));
        };
        let request = request.clone();
        let tokenizer = utils::resolve_tokenizer(ctx, "DecisionsPreparationStage::execute")
            .map_err(|error| *error)?;
        let names = ctx
            .components
            .parser_resolver
            .names_for(None, &ctx.input.model_id);
        let reading = symphony::reading(&names, &ctx.input.model_id, &ctx.components.templates)
            .map_err(|error| error::bad_request("invalid_parser_configuration", error))?;
        let answers_open_reasoning = reading.0.reasoning_open("");
        let (items, scoring) = prepare_decisions(&request, tokenizer, answers_open_reasoning)
            .await
            .map_err(|message| error::bad_request("unsupported_decisions_request", message))?;
        ctx.state.preparation = Some(PreparationOutput::Decisions { items, scoring });
        Ok(())
    }

    fn name(&self) -> &'static str {
        "DecisionsPreparation"
    }
}
