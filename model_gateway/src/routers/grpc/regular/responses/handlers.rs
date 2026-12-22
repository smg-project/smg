use std::{sync::Arc, time::Instant};

use axum::{http, response::Response};
use openai_protocol::responses::{ResponsesRequest, ResponsesResponse};
use tracing::debug;
use uuid::Uuid;

use super::{common::ResponsesCallContext, conversions, non_streaming, streaming};
use crate::{
    middleware::TenantRequestMeta,
    observability::metrics::metrics_labels,
    routers::{
        common::json_response,
        error,
        grpc::common::responses::{
            ensure_mcp_connection, load_history_mapped, streaming::with_issued_session,
            BackgroundStream, ResponsesContext,
        },
    },
    tenant::storage_tenant,
};

pub(crate) async fn route_responses(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    headers: Option<http::HeaderMap>,
    tenant_request_meta: TenantRequestMeta,
    model_id: String,
) -> Response {
    let is_streaming = request.stream.unwrap_or(false);
    if is_streaming {
        let params = ResponsesCallContext {
            headers,
            model_id,
            response_id: None,
            tenant_request_meta,
        };
        route_responses_streaming(ctx, request, params, None).await
    } else {
        let params = ResponsesCallContext {
            headers,
            model_id,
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
    response_id: String,
) -> Result<ResponsesResponse, Response> {
    let params = ResponsesCallContext {
        headers,
        model_id,
        response_id: Some(response_id),
        tenant_request_meta,
    };
    non_streaming::route_responses_internal(ctx, request, params)
        .await
        .map(|(responses_response, _issued)| responses_response)
}

/// Emits `response.queued` between `response.created` and `response.in_progress`.
pub(crate) async fn route_responses_background_stream(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    headers: Option<http::HeaderMap>,
    tenant_request_meta: TenantRequestMeta,
    model_id: String,
    background: BackgroundStream,
) -> Response {
    let params = ResponsesCallContext {
        headers,
        model_id,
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
    const ENDPOINT: &str = metrics_labels::ENDPOINT_RESPONSES;
    let start = Instant::now();
    let model_id = params.model_id.clone();
    ctx.pipeline.record_request(ENDPOINT, &model_id, false);
    match non_streaming::route_responses_internal(ctx, request, params).await {
        Ok((responses_response, issued)) => {
            ctx.pipeline.record_duration(ENDPOINT, &model_id, start);
            with_issued_session(json_response(&responses_response), issued)
        }
        Err(response) => {
            ctx.pipeline
                .record_error(Some(ENDPOINT), &model_id, &response);
            response
        }
    }
}

async fn route_responses_streaming(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    params: ResponsesCallContext,
    background: Option<BackgroundStream>,
) -> Response {
    let tenant = storage_tenant(&params.tenant_request_meta);
    let loaded = match load_history_mapped(ctx.history_stores(), &request, tenant.as_deref()).await
    {
        Ok(loaded) => loaded,
        Err(response) => return response,
    };

    let (has_mcp_tools, mcp_servers) = match ensure_mcp_connection(
        &ctx.mcp_orchestrator,
        &ctx.mcp_format_registry,
        loaded.request.tools.as_deref(),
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
            loaded,
            &request,
            params,
            mcp_servers,
            background,
        )
        .await;
    }

    let converted =
        conversions::responses_to_chat_mapped(&loaded.request, &loaded.input_item_indices);
    let (chat_request, input_indices) = match converted {
        Ok((req, indices)) => (Arc::new(req), Arc::new(indices)),
        Err(e) => {
            return error::bad_request(e.code(), e.to_string());
        }
    };

    streaming::convert_chat_stream_to_responses_stream(
        ctx,
        chat_request,
        input_indices,
        loaded.request.tools,
        params,
        &request,
        background,
    )
    .await
}
