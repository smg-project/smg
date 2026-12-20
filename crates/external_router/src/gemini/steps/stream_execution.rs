//! Both Gemini streaming steps return 501.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::gemini::{context::RequestContext, state::StepResult};

pub(crate) async fn stream_request_execution(
    _ctx: &mut RequestContext,
) -> Result<StepResult, Response> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        "streaming request execution not yet implemented",
    )
        .into_response())
}
