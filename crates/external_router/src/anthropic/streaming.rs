use std::{io, time::Instant};

use axum::{
    body::Body,
    http::{header, StatusCode},
    response::Response,
};
use bytes::Bytes;
use openai_protocol::messages::{InputContent, InputMessage, Role};
use smg_mcp::McpToolSession;
use tokio::sync::mpsc;
use tracing::{debug, error, warn, Instrument as _};

use super::{
    context::{RequestContext, RouterContext},
    mcp, sse, worker,
};
use crate::{
    error as router_error,
    error::extract_error_code_from_response,
    mcp_utils::DEFAULT_MAX_ITERATIONS,
    metrics::{error_reason_from_status, metrics_labels, Metrics},
    sse::SseEncoder,
};

const SSE_CHANNEL_SIZE: usize = 128;

pub(crate) async fn execute(router: &RouterContext, req_ctx: RequestContext) -> Response {
    if req_ctx.mcp_servers.is_some() {
        return execute_mcp_streaming(router, req_ctx);
    }
    execute_passthrough(router, &req_ctx).await
}

async fn execute_passthrough(router: &RouterContext, req_ctx: &RequestContext) -> Response {
    let model_id = &req_ctx.model_id;
    let start_time = Instant::now();

    worker::record_router_request(model_id, true);
    let (url, req_headers) = worker::build_request(&*req_ctx.worker, req_ctx.headers.as_ref());
    let client = req_ctx.worker.http_client();
    let response = match worker::send_request(
        &client,
        &url,
        &req_headers,
        &req_ctx.request,
        router.request_timeout,
        model_id,
        start_time,
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };

    build_streaming_response(response, model_id, start_time).await
}

async fn build_streaming_response(
    response: reqwest::Response,
    model_id: &str,
    start_time: Instant,
) -> Response {
    let status = response.status();

    if !status.is_success() {
        return build_streaming_error_response(response, model_id, start_time).await;
    }

    debug!(model = %model_id, status = %status, "Starting streaming response");

    Metrics::record_router_duration(
        metrics_labels::ROUTER_HTTP,
        metrics_labels::BACKEND_EXTERNAL,
        metrics_labels::CONNECTION_HTTP,
        model_id,
        "messages",
        start_time.elapsed(),
    );

    let headers = response.headers().clone();
    let body = Body::from_stream(response.bytes_stream());

    sse::build_sse_response(status, headers, body)
}

async fn build_streaming_error_response(
    response: reqwest::Response,
    model_id: &str,
    start_time: Instant,
) -> Response {
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if content_type
        .to_ascii_lowercase()
        .contains("text/event-stream")
    {
        warn!(model = %model_id, status = %status, "Streaming error response (SSE)");

        worker::record_failure_metrics(
            model_id,
            start_time,
            "streaming_error",
            error_reason_from_status(status),
        );

        let headers = response.headers().clone();
        let body = Body::from_stream(response.bytes_stream());

        return sse::build_sse_response(status, headers, body);
    }

    worker::handle_error_response(response, model_id, start_time).await
}

fn execute_mcp_streaming(router: &RouterContext, req_ctx: RequestContext) -> Response {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(SSE_CHANNEL_SIZE);

    let router = router.clone();

    let tool_loop = async move {
        if let Err(e) = run_tool_loop(tx.clone(), router, req_ctx).await {
            if e == sse::CLIENT_DISCONNECTED_ERROR {
                debug!(error = %e, "Streaming tool loop ended: client disconnected");
                return;
            }
            let shown = &e[..e.floor_char_boundary(512)];
            warn!(error = shown, "Streaming tool loop failed");
            let mut enc = SseEncoder::new();
            let _ = sse::send_error(&tx, &mut enc, &e).await;
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget streaming task; gateway shutdown need not wait for individual MCP tool loops"
    )]
    tokio::spawn(tool_loop.in_current_span());

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let body = Body::from_stream(stream);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(body)
        .unwrap_or_else(|e| {
            error!("Failed to build streaming response: {}", e);
            router_error::internal_error("response_build_failed", "Failed to build response")
        })
}

async fn run_tool_loop(
    tx: mpsc::Sender<Result<Bytes, io::Error>>,
    router: RouterContext,
    mut req_ctx: RequestContext,
) -> Result<(), String> {
    let session_id = format!("msg_{}", uuid::Uuid::now_v7());
    let mcp_servers = req_ctx.mcp_servers.take().unwrap_or_default();
    let session = McpToolSession::new(&router.mcp_orchestrator, mcp_servers, session_id);

    mcp::inject_mcp_tools_into_request(&mut req_ctx.request, &session);

    let mut global_index: u32 = 0;
    let mut total_input_tokens: u32 = 0;
    let mut total_output_tokens: u32 = 0;
    let mut is_first_iteration = true;
    let mut calls_run = 0;
    let mut encoder = SseEncoder::new();

    for _iteration in 0..DEFAULT_MAX_ITERATIONS {
        Metrics::record_mcp_tool_iteration(&req_ctx.model_id);

        let start_time = Instant::now();
        let response = send_streaming_request(&router, &req_ctx, start_time).await?;
        let response = upstream_answer(response, &req_ctx.model_id, start_time)?;

        let result = sse::consume_and_forward(
            &tx,
            &mut encoder,
            response,
            &mut global_index,
            is_first_iteration,
            |name| session.resolve_tool_server_label(name),
        )
        .await;

        let consumed = result.map_err(|e| stream_failure(e, &req_ctx.model_id, start_time))?;
        is_first_iteration = false;

        if let Some(ref usage) = consumed.usage {
            total_output_tokens += usage.output_tokens;
            if let Some(input) = usage.input_tokens {
                total_input_tokens += input;
            }
        }

        match mcp::process_iteration(
            &consumed.iteration,
            &session,
            &req_ctx.model_id,
            &mut calls_run,
        )
        .await
        {
            mcp::ToolLoopAction::Done => {
                sse::emit_final(
                    &tx,
                    &mut encoder,
                    consumed.iteration.stop_reason.as_ref(),
                    total_input_tokens,
                    total_output_tokens,
                )
                .await;
                return Ok(());
            }
            mcp::ToolLoopAction::Error(msg) => {
                return Err(msg);
            }
            mcp::ToolLoopAction::Continue(cont) => {
                for call in &cont.mcp_calls {
                    if !sse::emit_mcp_tool_result(&tx, &mut encoder, call, &mut global_index).await
                    {
                        return Ok(());
                    }
                }

                req_ctx.request.messages.push(InputMessage {
                    output_config: None,
                    clear_at: None,
                    role: Role::Assistant,
                    content: InputContent::Blocks(cont.assistant_blocks),
                });
                req_ctx.request.messages.push(InputMessage {
                    output_config: None,
                    clear_at: None,
                    role: Role::User,
                    content: InputContent::Blocks(cont.tool_result_blocks),
                });
            }
        }
    }

    warn!(
        "Streaming MCP tool loop exceeded max iterations ({})",
        DEFAULT_MAX_ITERATIONS
    );
    let error_msg = format!("MCP tool loop exceeded maximum iterations ({DEFAULT_MAX_ITERATIONS})");
    let _ = sse::send_error(&tx, &mut encoder, &error_msg).await;
    Ok(())
}

/// `start_time` is the iteration's start, the duration a failed send is counted with.
async fn send_streaming_request(
    router: &RouterContext,
    req_ctx: &RequestContext,
    start_time: Instant,
) -> Result<reqwest::Response, String> {
    worker::record_router_request(&req_ctx.model_id, true);

    let (url, req_headers) = worker::build_request(&*req_ctx.worker, req_ctx.headers.as_ref());
    let client = req_ctx.worker.http_client();
    let response = worker::send_request(
        &client,
        &url,
        &req_headers,
        &req_ctx.request,
        router.request_timeout,
        &req_ctx.model_id,
        start_time,
    )
    .await
    .map_err(|e| {
        format!(
            "Failed to send request to worker ({})",
            extract_error_code_from_response(&e)
        )
    })?;

    Ok(response)
}

fn upstream_answer(
    response: reqwest::Response,
    model_id: &str,
    start_time: Instant,
) -> Result<reqwest::Response, String> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    worker::record_failure_metrics(
        model_id,
        start_time,
        metrics_labels::ERROR_BACKEND,
        error_reason_from_status(status),
    );
    Err(format!("Worker returned error status: {status}"))
}

/// A client that went away is not counted, since that is no failure of the upstream.
fn stream_failure(error: sse::StreamFailure, model_id: &str, start_time: Instant) -> String {
    let labels = match &error {
        sse::StreamFailure::ClientGone => None,
        sse::StreamFailure::Timeout(_) => Some((
            metrics_labels::ERROR_TIMEOUT,
            metrics_labels::REASON_DEADLINE,
        )),
        sse::StreamFailure::Read(_) => Some((
            "streaming_error",
            metrics_labels::REASON_TRANSPORT_DISCONNECT,
        )),
        sse::StreamFailure::BadFrame(_) => {
            Some(("parse_error", metrics_labels::REASON_BAD_RESPONSE))
        }
    };
    if let Some((kind, reason)) = labels {
        worker::record_failure_metrics(model_id, start_time, kind, reason);
    }
    error.to_string()
}

#[cfg(test)]
#[path = "../../tests/unit/anthropic/streaming/tests.rs"]
mod tests;
