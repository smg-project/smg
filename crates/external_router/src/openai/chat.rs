use std::{sync::Arc, time::Instant};

use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::Response,
};
use futures_util::StreamExt;
use openai_protocol::{
    chat::ChatCompletionRequest, common::to_value_exact, model_type::Endpoint,
    profile::ProviderProfile,
};
use serde::Serialize;
use tokio_stream::wrappers::ReceiverStream;

use super::{
    context::{ComponentRefs, RequestContext, WorkerSelection},
    provider::ProviderRegistry,
    router::resolve_provider,
};
use crate::{
    error,
    header_utils::{apply_provider_headers, extract_auth_header},
    known,
    metrics::{
        bool_to_static_str, error_reason_for_refused_selection, error_reason_from_status,
        metrics_labels, Metrics,
    },
    retry::{
        is_request_timeout, is_retryable_response, request_timeout_response, RetryExecutor,
        REQUEST_TIMEOUT_CODE,
    },
    sse::{sse_channel, SseEncoder},
    tenant::TenantRequestMeta,
    upstream_body,
    worker::{SelectWorkerRequest, WorkerSource},
    RetryConfig,
};

pub(super) struct ChatRouterContext<'a> {
    pub workers: &'a Arc<dyn WorkerSource>,
    pub provider_registry: &'a ProviderRegistry,
    pub retry_config: &'a RetryConfig,
}

/// A send failure is returned without the request URL: callers see the error text.
async fn send_attempt(
    client: &reqwest::Client,
    url: &str,
    payload: &serde_json::Value,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&String>,
    streaming: bool,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut req = client.post(url).json(payload);
    let auth_header = extract_auth_header(headers, worker_api_key);
    req = apply_provider_headers(req, url, auth_header.as_ref());
    if streaming {
        req = req.header("Accept", "text/event-stream");
    }
    req.send().await.map_err(reqwest::Error::without_url)
}

const STREAM_ERROR_TYPE: &str = "stream_error";
const STREAM_ERROR_FALLBACK: &[u8] =
    b"data: {\"error\":{\"message\":\"Stream error\",\"type\":\"stream_error\"}}\n\n";

#[derive(Serialize)]
struct StreamErrorEvent<'a> {
    error: StreamErrorDetail<'a>,
}

#[derive(Serialize)]
struct StreamErrorDetail<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    error_type: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'static str>,
}

/// Last four relayed bytes, enough to spot `\n\n` or `\r\n\r\n` across chunks.
#[derive(Default)]
struct SentTail {
    bytes: [u8; 4],
    len: usize,
}

impl SentTail {
    fn note(&mut self, bytes: &[u8]) {
        let fresh = &bytes[bytes.len().saturating_sub(4)..];
        let keep = (4 - fresh.len()).min(self.len);
        let kept_from = self.len - keep;
        self.bytes.copy_within(kept_from..self.len, 0);
        self.bytes[keep..keep + fresh.len()].copy_from_slice(fresh);
        self.len = keep + fresh.len();
    }

    fn on_frame_boundary(&self) -> bool {
        let tail = &self.bytes[..self.len];
        tail.is_empty() || tail.ends_with(b"\n\n") || tail.ends_with(b"\r\n\r\n")
    }
}

fn stream_error_frame(error: &reqwest::Error) -> bytes::Bytes {
    let message = format!("Stream error: {error}");
    let event = StreamErrorEvent {
        error: StreamErrorDetail {
            message: &message,
            error_type: STREAM_ERROR_TYPE,
            code: is_request_timeout(error).then_some(REQUEST_TIMEOUT_CODE),
        },
    };
    let mut encoder = SseEncoder::new();
    encoder
        .encode_data(&event)
        .unwrap_or_else(|_| bytes::Bytes::from_static(STREAM_ERROR_FALLBACK))
}

/// Relay an upstream SSE body, closing a mid-stream read error with a `stream_error` event and
/// `[DONE]` on its own frame without the upstream URL.
fn relayed_body(resp: reqwest::Response, status: StatusCode) -> Response {
    let content_type = resp.headers().get(CONTENT_TYPE).cloned();
    let stream = resp.bytes_stream();
    let (tx, rx) = sse_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
    )]
    tokio::spawn(async move {
        let mut s = stream;
        let mut tail = SentTail::default();
        while let Some(chunk) = s.next().await {
            match chunk {
                Ok(bytes) => {
                    tail.note(&bytes);
                    if tx.send(Ok(bytes)).await.is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let e = e.without_url();
                    if !tail.on_frame_boundary()
                        && tx
                            .send(Ok(bytes::Bytes::from_static(b"\n\n")))
                            .await
                            .is_err()
                    {
                        break;
                    }
                    if tx.send(Ok(stream_error_frame(&e))).await.is_ok() {
                        // Receiver dropped means the client already disconnected.
                        let _ = tx.send(Ok(SseEncoder::done())).await;
                    }
                    break;
                }
            }
        }
    });
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        content_type.unwrap_or_else(|| HeaderValue::from_static("text/event-stream")),
    );
    response
}

async fn buffered_body(resp: reqwest::Response, status: StatusCode) -> Response {
    let content_type = resp.headers().get(CONTENT_TYPE).cloned();
    match resp.bytes().await.map_err(reqwest::Error::without_url) {
        Ok(body) => {
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = status;
            if let Some(ct) = content_type {
                response.headers_mut().insert(CONTENT_TYPE, ct);
            }
            response
        }
        Err(e) if is_request_timeout(&e) => {
            request_timeout_response(format!("Failed to read response: {e}"))
        }
        Err(e) => error::internal_error("upstream_error", format!("Failed to read response: {e}")),
    }
}

/// Normalize once before forwarding, using the requested model's validation profile as in
/// the HTTP routers. Upstreams that render prompts with the model's encoder need the
/// levels behind DeepSeek's effort aliases. Leave chat-template kwargs as sent.
fn chat_for_upstream(mut body: ChatCompletionRequest) -> ChatCompletionRequest {
    ProviderProfile::for_model(&body.model).normalize_chat_for_upstream(&mut body);
    body
}

pub(super) async fn route_chat(
    deps: &ChatRouterContext<'_>,
    headers: Option<&HeaderMap>,
    tenant_meta: &TenantRequestMeta,
    body: ChatCompletionRequest,
    model_id: &str,
) -> Response {
    let start = Instant::now();
    let model = model_id;
    let streaming = body.stream;
    let body = chat_for_upstream(body);

    Metrics::record_router_request(
        metrics_labels::ROUTER_OPENAI,
        metrics_labels::BACKEND_EXTERNAL,
        metrics_labels::CONNECTION_HTTP,
        model,
        metrics_labels::ENDPOINT_CHAT,
        bool_to_static_str(streaming),
    );

    let worker = match deps
        .workers
        .select(&SelectWorkerRequest {
            model_id: model,
            headers,
            router: Some(known::OPENAI),
            ..Default::default()
        })
        .await
    {
        Ok(w) => w,
        Err(response) => {
            Metrics::record_router_error(
                metrics_labels::ROUTER_OPENAI,
                metrics_labels::BACKEND_EXTERNAL,
                metrics_labels::CONNECTION_HTTP,
                model,
                metrics_labels::ENDPOINT_CHAT,
                metrics_labels::ERROR_NO_WORKERS,
                error_reason_for_refused_selection(response.status()),
            );
            return response;
        }
    };

    let mut payload = match to_value_exact(&body) {
        Ok(v) => v,
        Err(e) => {
            Metrics::record_router_error(
                metrics_labels::ROUTER_OPENAI,
                metrics_labels::BACKEND_EXTERNAL,
                metrics_labels::CONNECTION_HTTP,
                model,
                metrics_labels::ENDPOINT_CHAT,
                metrics_labels::ERROR_VALIDATION,
                metrics_labels::REASON_INVALID_REQUEST,
            );
            return error::bad_request(
                "invalid_request",
                format!("Failed to serialize request: {e}"),
            );
        }
    };

    payload["model"] = serde_json::Value::String(model.to_owned());

    let provider = resolve_provider(deps.provider_registry, worker.as_ref(), model);
    if let Err(e) = provider.transform_request(&mut payload, Endpoint::Chat) {
        Metrics::record_router_error(
            metrics_labels::ROUTER_OPENAI,
            metrics_labels::BACKEND_EXTERNAL,
            metrics_labels::CONNECTION_HTTP,
            model,
            metrics_labels::ENDPOINT_CHAT,
            metrics_labels::ERROR_VALIDATION,
            metrics_labels::REASON_INVALID_REQUEST,
        );
        return error::bad_request("invalid_request", format!("Provider transform error: {e}"));
    }

    let mut ctx = RequestContext::for_chat(
        Arc::new(body),
        headers.cloned(),
        Some(model_id.to_string()),
        ComponentRefs::None,
    );
    ctx.tenant_request_meta = Some(tenant_meta.clone());

    ctx.state.worker = Some(WorkerSelection {
        worker: Arc::clone(&worker),
        provider,
    });

    let url = format!("{}/v1/chat/completions", worker.url());

    let payload_json = Arc::new(payload);
    let headers_cloned = Arc::new(ctx.headers().cloned());
    let worker_api_key = Arc::new(worker.api_key().cloned());
    let is_streaming = ctx.is_streaming();
    let model_name: Arc<str> = Arc::from(model);

    let response = RetryExecutor::execute_response_with_retry(
        deps.retry_config,
        |_attempt| {
            // Pick up TLS rotations during retry backoff.
            let client = worker.http_client();
            let url = url.clone();
            let payload = Arc::clone(&payload_json);
            let headers = Arc::clone(&headers_cloned);
            let worker_api_key = Arc::clone(&worker_api_key);
            let worker = Arc::clone(&worker);
            let model_name = Arc::clone(&model_name);

            async move {
                let sent = send_attempt(
                    &client,
                    &url,
                    &payload,
                    (*headers).as_ref(),
                    (*worker_api_key).as_ref(),
                    is_streaming,
                )
                .await;
                let resp = match sent {
                    Ok(r) => r,
                    // The request's own timeout is terminal, even for a retryable status.
                    Err(e) if is_request_timeout(&e) => {
                        worker.record_outcome(504);
                        return request_timeout_response(format!(
                            "Failed to contact upstream: {e}"
                        ));
                    }
                    Err(e) => {
                        worker.record_outcome(503);
                        return error::service_unavailable(
                            "upstream_error",
                            format!("Failed to contact upstream: {e}"),
                        );
                    }
                };

                let status = resp.status();

                // Use the HTTP status for circuit breaking in both modes. Body read errors
                // reflect the connection, not worker health.
                worker.record_outcome(status.as_u16());

                if !status.is_success() {
                    // Sanitize refusals in full even for streams. Provider messages may
                    // identify the operator's account, as on the Responses routes.
                    upstream_body::answer_error(resp, &model_name).await
                } else if is_streaming {
                    relayed_body(resp, status)
                } else {
                    buffered_body(resp, status).await
                }
            }
        },
        |res, _attempt| is_retryable_response(res),
        |delay, attempt| {
            Metrics::record_worker_retry(
                metrics_labels::BACKEND_EXTERNAL,
                metrics_labels::ENDPOINT_CHAT,
            );
            Metrics::record_worker_retry_backoff(attempt, delay);
        },
        || {
            Metrics::record_worker_retries_exhausted(
                metrics_labels::BACKEND_EXTERNAL,
                metrics_labels::ENDPOINT_CHAT,
            );
        },
    )
    .await;

    if response.status().is_success() {
        Metrics::record_router_duration(
            metrics_labels::ROUTER_OPENAI,
            metrics_labels::BACKEND_EXTERNAL,
            metrics_labels::CONNECTION_HTTP,
            model,
            metrics_labels::ENDPOINT_CHAT,
            start.elapsed(),
        );
    } else {
        Metrics::record_router_error(
            metrics_labels::ROUTER_OPENAI,
            metrics_labels::BACKEND_EXTERNAL,
            metrics_labels::CONNECTION_HTTP,
            model,
            metrics_labels::ENDPOINT_CHAT,
            metrics_labels::ERROR_BACKEND,
            error_reason_from_status(response.status()),
        );
    }

    response
}

#[cfg(test)]
#[path = "../../tests/unit/openai/chat/tests.rs"]
mod tests;
