use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::gemini::{context::RequestContext, state::StepResult};

/// Planned MCP interception would use the transport in [`super::stream_execution`].
/// The task would receive a payload clone and the MCP orchestrator from `SharedComponents`.
///
/// - Keep `sequence_number` and `next_output_index` local to the task. Both start at zero.
///   Increase sequence numbers monotonically and start each handler at the next output index.
/// - Clear `is_first_iteration` on resume. Reuse the first response ID, skip lifecycle events
///   and continue remapping output indices sequentially across iterations.
/// - Buffer tool arguments. On `ExecuteTools`, forward the final event before leaving the
///   inner stream. Execute pending calls via `mcp_session`.
/// - Send results as SSE events before building the resume payload. With no tool calls,
///   send completion then `[DONE]`. An upstream error ends the loop with an SSE error event.
pub(crate) async fn stream_request_execution_with_tool(
    _ctx: &mut RequestContext,
) -> Result<StepResult, Response> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        "streaming with tool interception not yet implemented",
    )
        .into_response())
}
