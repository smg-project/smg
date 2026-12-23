use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::gemini::{context::RequestContext, state::StepResult};

pub(crate) async fn stream_request_execution_with_tool(
    _ctx: &mut RequestContext,
) -> Result<StepResult, Response> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        "streaming with tool interception not yet implemented",
    )
        .into_response())
}
