use axum::response::Response;

use super::{
    context::RequestContext,
    state::{RequestState, StepResult},
    steps,
};

pub(crate) async fn execute(ctx: &mut RequestContext) -> Response {
    loop {
        let result = match ctx.state {
            RequestState::SelectWorker => steps::worker_selection(ctx).await,

            RequestState::LoadPreviousInteraction => steps::previous_interaction_loading(ctx).await,

            RequestState::BuildRequest => steps::request_building(ctx).await,

            RequestState::NonStreamRequest => steps::non_stream_request_execution(ctx).await,

            RequestState::ProcessResponse => steps::response_processing(ctx).await,

            RequestState::StreamRequestWithTool => {
                steps::stream_request_execution_with_tool(ctx).await
            }

            RequestState::StreamRequest => steps::stream_request_execution(ctx).await,
        };

        match result {
            Ok(StepResult::Continue) => continue,
            Ok(StepResult::Response(resp)) => return resp,
            Err(resp) => return resp,
        }
    }
}
