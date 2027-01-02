use std::{error::Error as _, fmt::Write as _, sync::Arc, time::Instant};

use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::StreamExt;
use openai_protocol::{
    chat::ChatCompletionRequest, common::to_value_exact, model_type::Endpoint,
    profile::ProviderProfile,
};
use serde::{de, Serialize};
use tokio_stream::wrappers::ReceiverStream;
use tracing::{debug, warn, Instrument as _};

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
    sse::{find_frame_boundary_from, sse_channel, SentTail, SseEncoder, StreamFailureSignal},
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

const DELIMITER_OVERLAP: usize = 3;
const MAX_DELIMITER_BYTES: usize = 4;
const MAX_PENDING_FRAME_BYTES: usize = 1 << 20;

fn is_event_stream_content_type(content_type: &str) -> bool {
    content_type
        .split(';')
        .next()
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameKind {
    Other,
    Done,
    Error,
}

fn contains_error_literal(bytes: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"\"error\"";
    bytes.windows(NEEDLE.len()).any(|window| window == NEEDLE)
}

enum ProbeKey {
    Error,
    Type,
    Other,
}

impl<'de> de::Deserialize<'de> for ProbeKey {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl de::Visitor<'_> for Visitor {
            type Value = ProbeKey;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object key")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "error" => ProbeKey::Error,
                    "type" => ProbeKey::Type,
                    _ => ProbeKey::Other,
                })
            }
        }

        deserializer.deserialize_str(Visitor)
    }
}

struct MaybeErrorType(bool);

impl<'de> de::Deserialize<'de> for MaybeErrorType {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> de::Visitor<'de> for Visitor {
            type Value = MaybeErrorType;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(v == "error"))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(MaybeErrorType(false))
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<de::IgnoredAny>()?.is_some() {}
                Ok(MaybeErrorType(false))
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<de::IgnoredAny, de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(MaybeErrorType(false))
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

struct ErrorEventProbe(bool);

impl<'de> de::Deserialize<'de> for ErrorEventProbe {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> de::Visitor<'de> for Visitor {
            type Value = ErrorEventProbe;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut has_error = false;
                let mut is_type_error = false;
                while let Some(key) = map.next_key::<ProbeKey>()? {
                    match key {
                        ProbeKey::Error => {
                            has_error = map.next_value::<Option<de::IgnoredAny>>()?.is_some();
                        }
                        ProbeKey::Type => {
                            is_type_error = map.next_value::<MaybeErrorType>()?.0;
                        }
                        ProbeKey::Other => {
                            let _ = map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(ErrorEventProbe(has_error || is_type_error))
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

fn is_error_json(data: &[u8]) -> bool {
    if !contains_error_literal(data) {
        return false;
    }
    serde_json::from_slice::<ErrorEventProbe>(data).is_ok_and(|probe| probe.0)
}

fn inspect_frame(frame: &[u8]) -> FrameKind {
    let mut first_data: Option<&[u8]> = None;
    let mut joined_data: Option<Vec<u8>> = None;
    for line in frame.split(|&b| b == b'\n' || b == b'\r') {
        if line.is_empty() || line.starts_with(b":") {
            continue;
        }
        let value = if let Some(rest) = line.strip_prefix(b"data:") {
            rest.strip_prefix(b" ").unwrap_or(rest)
        } else if line == b"data" {
            b""
        } else {
            continue;
        };
        if let Some(buf) = joined_data.as_mut() {
            buf.push(b'\n');
            buf.extend_from_slice(value);
        } else if let Some(first) = first_data {
            let mut buf = Vec::with_capacity(first.len() + 1 + value.len());
            buf.extend_from_slice(first);
            buf.push(b'\n');
            buf.extend_from_slice(value);
            joined_data = Some(buf);
        } else {
            first_data = Some(value);
        }
    }
    let data = match (&joined_data, first_data) {
        (Some(buf), _) => buf.as_slice(),
        (None, Some(single)) => single,
        (None, None) => return FrameKind::Other,
    };
    if data == b"[DONE]" {
        return FrameKind::Done;
    }
    if is_error_json(data) {
        return FrameKind::Error;
    }
    FrameKind::Other
}

enum ReadyFrames {
    None,
    One(Bytes),
    Many(Vec<Bytes>),
}

impl ReadyFrames {
    fn push(&mut self, bytes: Bytes) {
        match std::mem::replace(self, Self::None) {
            Self::None => *self = Self::One(bytes),
            Self::One(first) => *self = Self::Many(vec![first, bytes]),
            Self::Many(mut list) => {
                list.push(bytes);
                *self = Self::Many(list);
            }
        }
    }
}

enum ReadyFramesIter {
    None,
    One(Option<Bytes>),
    Many(std::vec::IntoIter<Bytes>),
}

impl Iterator for ReadyFramesIter {
    type Item = Bytes;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::None => None,
            Self::One(slot) => slot.take(),
            Self::Many(iter) => iter.next(),
        }
    }
}

impl IntoIterator for ReadyFrames {
    type Item = Bytes;
    type IntoIter = ReadyFramesIter;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::None => ReadyFramesIter::None,
            Self::One(bytes) => ReadyFramesIter::One(Some(bytes)),
            Self::Many(list) => ReadyFramesIter::Many(list.into_iter()),
        }
    }
}

/// Buffers incomplete SSE frames up to `max_pending` so a mid-frame cut drops truncated JSON
/// while complete chunks forward zero-copy and frames beyond the bound pass through.
struct FrameBuffer {
    pending: Vec<u8>,
    searched: usize,
    max_pending: usize,
    streaming_oversized: bool,
    sent_tail: SentTail,
    saw_done: bool,
    saw_error: bool,
}

impl FrameBuffer {
    fn new(max_pending: usize) -> Self {
        Self {
            pending: Vec::new(),
            searched: 0,
            max_pending,
            streaming_oversized: false,
            sent_tail: SentTail::default(),
            saw_done: false,
            saw_error: false,
        }
    }

    fn emit(&mut self, bytes: Bytes, out: &mut ReadyFrames) {
        if bytes.is_empty() {
            return;
        }
        self.sent_tail.note(&bytes);
        out.push(bytes);
    }

    fn record_frame_kind(&mut self, kind: FrameKind) {
        match kind {
            FrameKind::Done => self.saw_done = true,
            FrameKind::Error => self.saw_error = true,
            FrameKind::Other => {}
        }
    }

    fn push(&mut self, mut chunk: Bytes) -> ReadyFrames {
        let mut out = ReadyFrames::None;
        while !chunk.is_empty() {
            if self.streaming_oversized {
                let tail = self.sent_tail.as_slice();
                let tail_overlap = tail.len().min(DELIMITER_OVERLAP);
                let tail_suffix = &tail[tail.len() - tail_overlap..];
                let head_len = chunk.len().min(MAX_DELIMITER_BYTES);
                let mut bridge = [0_u8; DELIMITER_OVERLAP + MAX_DELIMITER_BYTES];
                bridge[..tail_overlap].copy_from_slice(tail_suffix);
                bridge[tail_overlap..tail_overlap + head_len].copy_from_slice(&chunk[..head_len]);
                let mut bpos = 0;
                let mut crossed = None;
                while let Ok((pos, delim_len)) =
                    find_frame_boundary_from(&bridge[..tail_overlap + head_len], bpos)
                {
                    if pos >= tail_overlap {
                        break;
                    }
                    if pos + delim_len > tail_overlap {
                        crossed = Some(pos + delim_len - tail_overlap);
                        break;
                    }
                    bpos = pos + delim_len;
                }
                if let Some(cut) = crossed {
                    let finish = chunk.split_to(cut);
                    self.emit(finish, &mut out);
                    self.streaming_oversized = false;
                    continue;
                }
                if let Ok((pos, delim_len)) = find_frame_boundary_from(&chunk, 0) {
                    let finish = chunk.split_to(pos + delim_len);
                    self.emit(finish, &mut out);
                    self.streaming_oversized = false;
                    continue;
                }
                self.emit(chunk, &mut out);
                break;
            }

            if self.pending.is_empty() {
                let mut start = 0;
                let tail_searched = loop {
                    match find_frame_boundary_from(&chunk[start..], 0) {
                        Ok((end, delim_len)) => {
                            let frame_end = start + end + delim_len;
                            let kind = inspect_frame(&chunk[start..frame_end]);
                            self.record_frame_kind(kind);
                            start = frame_end;
                        }
                        Err(resume) => break resume,
                    }
                };
                if start == chunk.len() {
                    self.emit(chunk, &mut out);
                    break;
                }
                if start > 0 {
                    let complete = chunk.split_to(start);
                    self.emit(complete, &mut out);
                }
                if chunk.len() > self.max_pending {
                    self.emit(chunk, &mut out);
                    self.streaming_oversized = true;
                    break;
                }
                self.pending.extend_from_slice(&chunk);
                self.searched = tail_searched;
                break;
            }

            let room = self.max_pending.saturating_sub(self.pending.len());
            let take = if chunk.len() <= room {
                chunk.len()
            } else {
                chunk.len().min(room + MAX_DELIMITER_BYTES)
            };
            let part = chunk.split_to(take);
            self.pending.extend_from_slice(&part);

            let mut start = 0;
            let mut from = self.searched;
            let tail_searched = loop {
                match find_frame_boundary_from(&self.pending[start..], from) {
                    Ok((end, delim_len)) => {
                        let frame_end = start + end + delim_len;
                        let kind = inspect_frame(&self.pending[start..frame_end]);
                        self.record_frame_kind(kind);
                        start = frame_end;
                        from = 0;
                    }
                    Err(resume) => break resume,
                }
            };
            if start > 0 {
                let complete = if start == self.pending.len() {
                    std::mem::take(&mut self.pending)
                } else {
                    let rest = self.pending.split_off(start);
                    std::mem::replace(&mut self.pending, rest)
                };
                self.searched = tail_searched;
                self.emit(Bytes::from(complete), &mut out);
                if self.pending.len() > self.max_pending {
                    let overflow = std::mem::take(&mut self.pending);
                    self.searched = 0;
                    self.emit(Bytes::from(overflow), &mut out);
                    self.streaming_oversized = true;
                }
                continue;
            }

            if self.pending.len() > self.max_pending {
                let overflow = std::mem::take(&mut self.pending);
                self.searched = 0;
                self.emit(Bytes::from(overflow), &mut out);
                self.streaming_oversized = true;
                continue;
            }

            self.searched = tail_searched;
        }
        out
    }

    fn finish(&mut self) -> Option<Bytes> {
        if self.pending.is_empty() {
            return None;
        }
        self.searched = 0;
        let tail = Bytes::from(std::mem::take(&mut self.pending));
        self.sent_tail.note(&tail);
        Some(tail)
    }

    fn discard_pending(&mut self) {
        self.pending.clear();
        self.searched = 0;
    }

    fn in_oversized_frame(&self) -> bool {
        self.streaming_oversized
    }

    fn saw_done(&self) -> bool {
        self.saw_done
    }

    fn saw_error(&self) -> bool {
        self.saw_error
    }
}

fn error_chain(error: &reqwest::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(inner) = source {
        let _ = write!(text, ": {inner}");
        source = inner.source();
    }
    text
}

fn stream_error_frame(error: &reqwest::Error) -> Bytes {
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
        .unwrap_or_else(|_| Bytes::from_static(STREAM_ERROR_FALLBACK))
}

fn record_stream_error(model: &str, error: &reqwest::Error) {
    let (error_type, reason) = if is_request_timeout(error) {
        (
            metrics_labels::ERROR_TIMEOUT,
            metrics_labels::REASON_DEADLINE,
        )
    } else {
        (
            "streaming_error",
            metrics_labels::REASON_TRANSPORT_DISCONNECT,
        )
    };
    Metrics::record_router_error(
        metrics_labels::ROUTER_OPENAI,
        metrics_labels::BACKEND_EXTERNAL,
        metrics_labels::CONNECTION_HTTP,
        model,
        metrics_labels::ENDPOINT_CHAT,
        error_type,
        reason,
    );
}

fn record_stream_failure(model: &str, error: &reqwest::Error) {
    let cause = error_chain(error);
    tracing::Span::current().record("otel.status_code", "ERROR");
    warn!(model = %model, error = %cause, "Upstream chat stream failed mid-body");
    record_stream_error(model, error);
}

/// Relay an upstream streaming body: SSE responses buffer incomplete frames and close mid-stream
/// read errors with `stream_error` + `[DONE]` (aborting mid-oversized cuts, suppressing duplicates
/// after upstream errors or `[DONE]`); non-SSE bodies abort.
fn relayed_body(resp: reqwest::Response, status: StatusCode, model: Arc<str>) -> Response {
    let content_type = resp.headers().get(CONTENT_TYPE).cloned();
    let upstream_sse = match content_type.as_ref() {
        Some(ct) => ct.to_str().is_ok_and(is_event_stream_content_type),
        None => status.is_success(),
    };
    let stream = resp.bytes_stream();
    let (tx, rx) = sse_channel();
    let failure = upstream_sse.then(StreamFailureSignal::default);
    let task_failure = failure.clone();
    let task = async move {
        let mut s = stream;
        let client_gone = tx.closed();
        tokio::pin!(client_gone);
        if !upstream_sse {
            loop {
                let chunk = tokio::select! {
                    biased;
                    () = &mut client_gone => break,
                    chunk = s.next() => chunk,
                };
                let Some(chunk) = chunk else {
                    break;
                };
                match chunk {
                    Ok(bytes) => {
                        if tx.send(Ok(bytes)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let e = e.without_url();
                        record_stream_failure(&model, &e);
                        let _ = tx
                            .send(Err(std::io::Error::other(format!("Stream error: {e}"))))
                            .await;
                        break;
                    }
                }
            }
            return;
        }

        let mut frames = FrameBuffer::new(MAX_PENDING_FRAME_BYTES);
        let mut completed = true;
        loop {
            let chunk = tokio::select! {
                biased;
                () = &mut client_gone => {
                    completed = false;
                    break;
                }
                chunk = s.next() => chunk,
            };
            let Some(chunk) = chunk else {
                break;
            };
            match chunk {
                Ok(bytes) => {
                    let mut client_left = false;
                    for piece in frames.push(bytes) {
                        if tx.send(Ok(piece)).await.is_err() {
                            client_left = true;
                            break;
                        }
                    }
                    if client_left {
                        completed = false;
                        break;
                    }
                }
                Err(e) => {
                    completed = false;
                    frames.discard_pending();
                    let e = e.without_url();
                    if frames.in_oversized_frame() {
                        record_stream_failure(&model, &e);
                        let _ = tx
                            .send(Err(std::io::Error::other(format!("Stream error: {e}"))))
                            .await;
                        break;
                    }
                    if frames.saw_done() {
                        let cause = error_chain(&e);
                        debug!(
                            model = %model,
                            error = %cause,
                            "Upstream chat stream closed with error after [DONE]"
                        );
                        break;
                    }
                    record_stream_failure(&model, &e);
                    if let Some(signal) = &task_failure {
                        signal.tell();
                    }
                    if frames.saw_error() || tx.send(Ok(stream_error_frame(&e))).await.is_ok() {
                        let _ = tx.send(Ok(SseEncoder::done())).await;
                    }
                    break;
                }
            }
        }
        if completed {
            if let Some(tail) = frames.finish() {
                let _ = tx.send(Ok(tail)).await;
            }
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
    )]
    tokio::spawn(task.in_current_span());
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *response.status_mut() = status;
    if let Some(ct) = content_type {
        response.headers_mut().insert(CONTENT_TYPE, ct);
    } else if upstream_sse {
        response
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    }
    if let Some(signal) = failure {
        signal.carry(&mut response);
    }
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
                    relayed_body(resp, status, model_name)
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
