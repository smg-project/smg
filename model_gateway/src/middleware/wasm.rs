use std::{
    convert::Infallible,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use axum::{
    body::{Body, HttpBody},
    extract::{Request, State},
    http::{header, response::Parts, HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::future::{BoxFuture, Either};
use openai_protocol::validated::{
    broken_gzip_message, gunzipped, under_gzip_alone, with_accept_encoding_identity,
};
use tower::{Layer, Service};
use tracing::{error, warn};

use super::{
    edge_body::BodyDuties,
    request_id::{generate_request_id, RequestId},
};
use crate::{
    routers::error,
    server::AppState,
    wasm::{
        module::{MiddlewareAttachPoint, WasmModuleAttachPoint},
        module_manager::WasmModuleManager,
        spec::{
            apply_modify_action_to_headers, build_wasm_headers_from_axum_headers,
            smg::gateway::middleware_types::{
                Action, ModifyAction, Request as WasmRequest, Response as WasmResponse,
            },
        },
        types::WasmComponentInput,
    },
};

async fn call_next<S>(mut next: S, request: Request<Body>) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    match next.call(request).await {
        Ok(response) => response,
        Err(err) => match err {},
    }
}

async fn run_wasm<S>(app_state: Arc<AppState>, request: Request<Body>, next: S) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    if !app_state.context.router_config.enable_wasm {
        return call_next(next, request).await;
    }
    let Some(wasm_manager) = &app_state.context.wasm_manager else {
        return call_next(next, request).await;
    };

    let request_id = request
        .extensions()
        .get::<RequestId>()
        .map(|r| r.0.clone())
        .unwrap_or_else(|| generate_request_id(request.uri().path()));

    let limit = app_state.context.router_config.max_payload_size;
    let request = match run_request_hook(wasm_manager, request, &request_id, limit).await {
        RequestHook::Run(request) => request,
        RequestHook::RunUnhooked(request) => return call_next(next, request).await,
        RequestHook::Answer(response) => return response,
    };
    let response = call_next(next, request).await;
    run_response_hook(wasm_manager, response).await
}

pub async fn wasm_middleware(
    State(app_state): State<Arc<AppState>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    run_wasm(app_state, request, next).await
}

/// Optional WASM layer keeping `S` unnested in a single `ServiceBuilder` stack.
#[derive(Clone)]
pub(crate) struct WasmLayer(pub(crate) Option<Arc<AppState>>);

impl<S> Layer<S> for WasmLayer {
    type Service = WasmService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        WasmService {
            inner,
            app_state: self.0.clone(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct WasmService<S> {
    inner: S,
    app_state: Option<Arc<AppState>>,
}

impl<S> Service<Request<Body>> for WasmService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<S::Future, BoxFuture<'static, Result<Response, Infallible>>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        let Some(app_state) = &self.app_state else {
            return Either::Left(self.inner.call(request));
        };
        let clone = self.inner.clone();
        let ready = std::mem::replace(&mut self.inner, clone);
        let app_state = Arc::clone(app_state);
        Either::Right(Box::pin(async move {
            Ok(run_wasm(app_state, request, ready).await)
        }))
    }
}

enum RequestHook {
    Run(Request<Body>),
    RunUnhooked(Request<Body>),
    Answer(Response),
}

/// Decode only bodies matching `under_gzip_alone`, with the JSON extractor's decoder, so modules
/// and the handler see the same bytes unless a module replaces them.
async fn run_request_hook(
    wasm_manager: &WasmModuleManager,
    request: Request<Body>,
    request_id: &str,
    max_payload_size: usize,
) -> RequestHook {
    let attach_point = WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest);
    let modules = match wasm_manager.get_modules_by_attach_point(attach_point.clone()) {
        Ok(modules) => modules,
        Err(e) => {
            error!("Failed to get WASM modules for OnRequest: {}", e);
            return RequestHook::RunUnhooked(request);
        }
    };
    if modules.is_empty() {
        return RequestHook::Run(request);
    }

    let decoded = under_gzip_alone(&request);
    let request = if decoded {
        match gunzipped(request) {
            Ok(request) => request,
            Err(message) => {
                return RequestHook::Answer(with_accept_encoding_identity(error::create_error(
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "json_parse_error",
                    &message,
                )));
            }
        }
    } else {
        request
    };

    let (parts, body) = request.into_parts();
    let method = parts.method;
    let uri = parts.uri;
    let mut headers = parts.headers;
    let extensions = parts.extensions;

    let cap = wasm_manager.get_max_body_size();
    let under_payload_limit = decoded && max_payload_size <= cap;
    let max_body_size = if under_payload_limit {
        max_payload_size
    } else {
        cap
    };
    let mut body_replaced = false;
    // Measure upload wait here, before the body deadline layer sees only buffered bytes.
    let body = super::body_timeout::upload_measured(body);
    let mut body_bytes = match axum::body::to_bytes(body, max_body_size).await {
        Ok(bytes) => bytes.to_vec(),
        Err(e) if super::body_timeout::crossed_payload_limit(&e) => {
            warn!("Request body over the limit before WASM processing: {}", e);
            if under_payload_limit {
                return RequestHook::Answer(super::body_timeout::request_body_too_large_response());
            }
            return RequestHook::Answer(error::create_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                super::body_timeout::REQUEST_BODY_TOO_LARGE,
                "Request body exceeded the payload limit",
            ));
        }
        Err(e) => {
            if let Some(message) = broken_gzip_message(&e) {
                return RequestHook::Answer(error::bad_request("json_parse_error", message));
            }
            error!("Failed to read request body for WASM processing: {}", e);
            return RequestHook::Answer(error::bad_request(
                "wasm_request_body_unreadable",
                format!("Failed to read request body: {e}"),
            ));
        }
    };
    if decoded {
        frame_decoded(&mut headers, body_bytes.len());
    }

    let method_str = method.to_string();
    let path_str = uri.path().to_string();
    let query_str = uri.query().unwrap_or("").to_string();

    for module in modules {
        let wasm_request = WasmRequest {
            method: method_str.clone(),
            path: path_str.clone(),
            query: query_str.clone(),
            headers: build_wasm_headers_from_axum_headers(&headers),
            body: body_bytes.clone(),
            request_id: request_id.to_string(),
            now_epoch_ms: now_epoch_ms(),
        };
        let Some(action) = wasm_manager
            .execute_module_for_attach_point(
                &module,
                attach_point.clone(),
                WasmComponentInput::MiddlewareRequest(wasm_request),
            )
            .await
        else {
            continue;
        };
        match action {
            Action::Continue => {}
            Action::Reject(status) => {
                return RequestHook::Answer(
                    StatusCode::from_u16(status)
                        .unwrap_or(StatusCode::BAD_REQUEST)
                        .into_response(),
                );
            }
            Action::Modify(modify) => {
                body_replaced |= apply_modify(&mut headers, &mut body_bytes, modify);
            }
        }
    }

    frame_body(&mut headers, body_bytes.len(), body_replaced);
    let mut final_request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::from(body_bytes))
        .unwrap_or_else(|_| Request::new(Body::empty()));
    *final_request.headers_mut() = headers;
    *final_request.extensions_mut() = extensions;
    RequestHook::Run(final_request)
}

/// Pass streaming responses and ones known to exceed the cap through untouched: buffering breaks
/// SSE and can exhaust memory, and a body read past the cap cannot be relayed.
async fn run_response_hook(wasm_manager: &WasmModuleManager, response: Response) -> Response {
    let attach_point = WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse);
    let modules = match wasm_manager.get_modules_by_attach_point(attach_point.clone()) {
        Ok(modules) => modules,
        Err(e) => {
            error!("Failed to get WASM modules for OnResponse: {}", e);
            return response;
        }
    };
    if modules.is_empty() {
        return response;
    }

    if is_streaming(&response) {
        warn!("Skipping WASM OnResponse for streaming response; OnResponse modules do not apply to streaming");
        return response;
    }

    let max_body_size = wasm_manager.get_max_body_size();
    if known_to_exceed(&response, max_body_size) {
        warn!(
            "Skipping WASM OnResponse for a response over the body limit ({} bytes); OnResponse modules do not apply to it",
            max_body_size
        );
        return response;
    }

    let (mut parts, body) = response.into_parts();
    let mut status = parts.status;
    let mut headers = std::mem::take(&mut parts.headers);
    let mut body_replaced = false;
    let mut body_bytes = match axum::body::to_bytes(body, max_body_size).await {
        Ok(bytes) => bytes.to_vec(),
        Err(e) if super::body_timeout::crossed_payload_limit(&e) => {
            error!(
                "Response body over the WASM body limit ({} bytes) whose size was not known before the read; the response cannot be relayed",
                max_body_size
            );
            let answer = error::internal_error(
                "wasm_response_body_too_large",
                "Response body exceeded the WASM middleware's body limit",
            );
            return BodyDuties::replace(parts, answer);
        }
        Err(e) => {
            error!("Failed to read response body for WASM processing: {}", e);
            let answer = error::internal_error(
                "wasm_response_body_unreadable",
                "Failed to read response body",
            );
            return BodyDuties::replace(parts, answer);
        }
    };

    for module in modules {
        let wasm_response = WasmResponse {
            status: status.as_u16(),
            headers: build_wasm_headers_from_axum_headers(&headers),
            body: body_bytes.clone(),
        };
        let Some(action) = wasm_manager
            .execute_module_for_attach_point(
                &module,
                attach_point.clone(),
                WasmComponentInput::MiddlewareResponse(wasm_response),
            )
            .await
        else {
            continue;
        };
        match action {
            Action::Continue => {}
            Action::Reject(status_code) => {
                let status = StatusCode::from_u16(status_code).unwrap_or(StatusCode::BAD_REQUEST);
                return rebuild_response(parts, status, headers, body_bytes, body_replaced);
            }
            Action::Modify(modify) => {
                if let Some(new_status) = modify.status {
                    status = StatusCode::from_u16(new_status).unwrap_or(status);
                }
                body_replaced |= apply_modify(&mut headers, &mut body_bytes, modify);
            }
        }
    }

    rebuild_response(parts, status, headers, body_bytes, body_replaced)
}

/// The size hint's lower bound is exact for an in-memory body and may be zero for a stream.
fn known_to_exceed(response: &Response, max_body_size: usize) -> bool {
    let declared: Option<usize> = response
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());
    declared.is_some_and(|length| length > max_body_size)
        || response.body().size_hint().lower() > max_body_size as u64
}

/// Relayed event streams carry neither length nor transfer encoding, leaving only the media type.
fn is_streaming(response: &Response) -> bool {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            super::sse_keepalive::names_event_stream(ct)
                || ct.contains("text/event-stream")
                || ct.contains("application/x-ndjson")
        })
        || response
            .headers()
            .get(header::TRANSFER_ENCODING)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|te| te.contains("chunked"))
}

/// Keep the original parts so the admission permit, request span and keep-alive
/// survive in the response extensions.
fn rebuild_response(
    mut parts: Parts,
    status: StatusCode,
    mut headers: HeaderMap,
    body: Vec<u8>,
    body_replaced: bool,
) -> Response {
    frame_body(&mut headers, body.len(), body_replaced);
    parts.status = status;
    parts.headers = headers;
    Response::from_parts(parts, Body::from(body))
}

/// Returns whether the module replaced the body; on replacement, clear the old content encoding
/// before header edits so the module can declare its own.
fn apply_modify(headers: &mut HeaderMap, body: &mut Vec<u8>, modify: ModifyAction) -> bool {
    if modify.body_replace.is_some() {
        headers.remove(header::CONTENT_ENCODING);
    }
    apply_modify_action_to_headers(headers, &modify);
    match modify.body_replace {
        Some(new_body) => {
            *body = new_body;
            true
        }
        None => false,
    }
}

/// Preserve any declared length on an empty unreplaced body: HEAD or 304 may describe the entity.
fn frame_body(headers: &mut HeaderMap, len: usize, body_replaced: bool) {
    if body_replaced || len > 0 {
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
    }
    headers.remove(header::TRANSFER_ENCODING);
}

/// Decoding removes the wire encoding and length. Apply [`frame_body`] before the
/// first module so it sees the decoded length only for a nonempty body.
fn frame_decoded(headers: &mut HeaderMap, len: usize) {
    frame_body(headers, len, false);
}

fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_millis(0))
        .as_millis() as u64
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/wasm/tests.rs"]
mod tests;
