//! Foreground `POST /v1/responses` returns a full response by default or SSE for `stream: true`.
//!
//! ```text
//! route_responses()
//!   ├─► route_responses_sync()  → non_streaming::route_responses_internal()
//!   └─► route_responses_streaming()
//!       ├─► streaming::execute_tool_loop_streaming() (MCP tools)
//!       └─► streaming::convert_chat_stream_to_responses_stream() (no MCP)
//! ```

use std::sync::Arc;

use axum::{http, response::Response};
use openai_protocol::{
    profile::ProviderProfile,
    responses::{ResponsesRequest, ResponsesResponse},
};
use tracing::debug;
use uuid::Uuid;

use super::{common::ResponsesCallContext, conversions, non_streaming, streaming};
use crate::{
    middleware::TenantRequestMeta,
    routers::{
        common::json_response,
        error,
        grpc::common::responses::{
            ensure_mcp_connection, load_history, streaming::with_issued_session, BackgroundStream,
            ResponsesContext,
        },
    },
    tenant::storage_tenant,
};

/// Scope history to the caller's tenant. Preserve the HTTP status of errors from `load_history`.
pub(crate) async fn route_responses(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    headers: Option<http::HeaderMap>,
    tenant_request_meta: TenantRequestMeta,
    model_id: String,
    provider: ProviderProfile,
) -> Response {
    let is_streaming = request.stream.unwrap_or(false);
    if is_streaming {
        let params = ResponsesCallContext {
            headers,
            model_id,
            provider,
            response_id: None,
            tenant_request_meta,
        };
        route_responses_streaming(ctx, request, params, None).await
    } else {
        let params = ResponsesCallContext {
            headers,
            model_id,
            provider,
            response_id: Some(format!("resp_{}", Uuid::now_v7())),
            tenant_request_meta,
        };
        route_responses_sync(ctx, request, params).await
    }
}

/// For `background: true` without streaming, the client gets `queued` before the worker runs.
/// Pass the queued ID so the sync path can store the terminal response under it.
pub(crate) async fn route_responses_background(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    headers: Option<http::HeaderMap>,
    tenant_request_meta: TenantRequestMeta,
    model_id: String,
    provider: ProviderProfile,
    response_id: String,
) -> Result<ResponsesResponse, Response> {
    let params = ResponsesCallContext {
        headers,
        model_id,
        provider,
        response_id: Some(response_id),
        tenant_request_meta,
    };
    non_streaming::route_responses_internal(ctx, request, params)
        .await
        .map(|(responses_response, _issued)| responses_response)
}

/// Stream under the queued ID, with `response.queued` between `response.created` and
/// `response.in_progress`. The stream can return an issued session ID once the first turn starts.
pub(crate) async fn route_responses_background_stream(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    headers: Option<http::HeaderMap>,
    tenant_request_meta: TenantRequestMeta,
    model_id: String,
    provider: ProviderProfile,
    background: BackgroundStream,
) -> Response {
    let params = ResponsesCallContext {
        headers,
        model_id,
        provider,
        response_id: Some(background.id().to_string()),
        tenant_request_meta,
    };
    route_responses_streaming(ctx, request, params, Some(background)).await
}

async fn route_responses_sync(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    params: ResponsesCallContext,
) -> Response {
    match non_streaming::route_responses_internal(ctx, request, params).await {
        Ok((responses_response, issued)) => {
            with_issued_session(json_response(&responses_response), issued)
        }
        Err(response) => response,
    }
}

async fn route_responses_streaming(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    params: ResponsesCallContext,
    background: Option<BackgroundStream>,
) -> Response {
    let tenant = storage_tenant(&params.tenant_request_meta);
    let modified_request =
        match load_history(ctx.history_stores(), &request, tenant.as_deref()).await {
            Ok(req) => req,
            Err(response) => return response,
        };

    let (has_mcp_tools, mcp_servers) = match ensure_mcp_connection(
        &ctx.mcp_orchestrator,
        &ctx.mcp_format_registry,
        modified_request.tools.as_deref(),
    )
    .await
    {
        Ok(result) => result,
        Err(response) => return response,
    };

    if has_mcp_tools {
        debug!("MCP tools detected in streaming mode, using streaming tool loop");

        return streaming::execute_tool_loop_streaming(
            ctx,
            modified_request,
            &request,
            params,
            mcp_servers,
            background,
        )
        .await;
    }

    let converted = conversions::responses_to_chat(&modified_request, params.provider);
    let chat_request = match converted {
        Ok(req) => Arc::new(req),
        Err(e) => {
            return error::bad_request(e.code(), e.to_string());
        }
    };

    streaming::convert_chat_stream_to_responses_stream(
        ctx,
        chat_request,
        modified_request.tools,
        params,
        &request,
        background,
    )
    .await
}
