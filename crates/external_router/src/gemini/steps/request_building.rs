use axum::response::Response;
use openai_protocol::common::to_value_exact;
use serde_json::Value;

use crate::{
    error,
    gemini::{
        context::RequestContext,
        state::{RequestState, StepResult},
    },
};

/// Model persistence belongs to the gateway. Reject model requests with `store=true` (501)
/// and set `store=false` on model payloads sent upstream. Leave agent requests' `store`
/// unchanged because the upstream API requires `true` for background agents.
pub(crate) async fn request_building(ctx: &mut RequestContext) -> Result<StepResult, Response> {
    if ctx.input.original_request.agent.is_none() && ctx.input.original_request.store {
        return Err(error::not_implemented(
            "not_implemented",
            "Interaction persistence (store=true) is not yet implemented for model requests",
        ));
    }

    // Avoid widening parsed `f32` values when serializing the payload.
    let mut payload = to_value_exact(ctx.input.original_request.as_ref()).map_err(|e| {
        tracing::error!(error = %e, "Failed to serialize Gemini interactions request");
        error::internal_error("internal_error", "Failed to build upstream request payload")
    })?;

    transform_payload(&mut payload, ctx);

    // For requests with `McpServer` tools, the plan is to validate connectivity before
    // creating a request-scoped `McpToolSession`. Keep it and the tool loop state on the
    // context and expose MCP tools upstream only as functions.
    let has_mcp_tools = false;

    ctx.processing.payload = Some(payload);

    if ctx.input.original_request.stream {
        if has_mcp_tools {
            ctx.state = RequestState::StreamRequestWithTool;
        } else {
            ctx.state = RequestState::StreamRequest;
        }
    } else {
        ctx.state = RequestState::NonStreamRequest;
    }
    Ok(StepResult::Continue)
}

fn transform_payload(payload: &mut Value, ctx: &RequestContext) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };

    if let Some(model_id) = &ctx.input.model_id {
        if ctx.input.original_request.agent.is_none() {
            obj.insert("model".to_string(), Value::String(model_id.clone()));
        }
    }

    if ctx.input.original_request.agent.is_none() {
        obj.insert("store".to_string(), Value::Bool(false));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/gemini/steps/request_building/tests.rs"]
mod tests;
