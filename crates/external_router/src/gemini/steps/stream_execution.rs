//! Both Gemini streaming steps return 501. In the planned transport, the terminal step
//! would wrap the unbounded channel's receiver in an SSE `StepResult::Response`.
//! A background task would POST `ctx.processing.payload` to `ctx.processing.upstream_url`
//! with headers from `ctx.input.headers` and `Accept: text/event-stream`.
//! Connection errors and non-success statuses would end the stream with an SSE error event.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::gemini::{context::RequestContext, state::StepResult};

/// Planned passthrough without MCP interception. Record circuit breaker success after a
/// successful HTTP status, before reading events. Patch only `store` and
/// `previous_interaction_id` before forwarding. If `store` is true, accumulate the response
/// and persist it at stream end. Finish successful streams with `data: [DONE]\n\n` either way.
pub(crate) async fn stream_request_execution(
    _ctx: &mut RequestContext,
) -> Result<StepResult, Response> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        "streaming request execution not yet implemented",
    )
        .into_response())
}
