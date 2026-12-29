//! Vertex AI's gRPC method `PredictionService.ChatCompletions`: an envelope around a request to
//! `/v1/chat/completions`. It comes off in front of the whole HTTP app and goes back around the
//! answer, so a call is authenticated, admitted, routed, counted and logged as that request is.

use std::{
    borrow::Cow,
    collections::HashMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    task::Poll,
    time::Duration,
};

use axum::{
    body::{to_bytes, Body, BodyDataStream, HttpBody as _},
    extract::{MatchedPath, Path, Request, State},
    http::{header, HeaderMap, HeaderValue, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::post,
    Router,
};
use bytes::{Bytes, BytesMut};
use futures::{stream, StreamExt};
use memchr::memmem;
use openai_protocol::UNKNOWN_MODEL_ID;
use serde::{Deserialize, Deserializer};
use serde_json::{
    json,
    value::{RawValue, Value},
};
use smg_external_router::sse::parse_block;
use tokio::time::{timeout_at, Instant};
use tonic::{
    codec::{Codec, CompressionEncoding, EncodeBody, SingleMessageCompressionOverride, Streaming},
    metadata::MetadataMap,
    Code, Status,
};
use tonic_prost::ProstCodec;
use tonic_types::{ErrorDetails, StatusExt};
use tower::ServiceExt;
use tracing::debug;

use crate::{
    middleware::sse_keepalive::names_event_stream,
    routers::common::{
        snapshot::WorkerRegistry,
        sse_rechunk::{find_frame_end, DELIMITER_OVERLAP, MAX_FRAME_BYTES},
    },
};

const SERVICE: &str = "/google.cloud.aiplatform.v1beta1.PredictionService/{method}";
const GRPC: &str = "application/grpc";

/// Room for the fields around the JSON, whose own size the app judges.
const ENVELOPE_BYTES: usize = 64 * 1024;
const MAX_ERROR_BYTES: usize = 1024 * 1024;
/// The bytes of a status message and of another field of its error. A status goes out in headers,
/// of which many clients take 8 KiB, and its message is in them twice.
const MAX_MESSAGE: usize = 1024;
const MAX_FIELD: usize = 256;
/// The time that a stream has to end after its last event.
const END_WAIT: Duration = Duration::from_secs(1);

/// `google.api.HttpBody`, without its `extensions`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct HttpBody {
    /// A `string`, whose wire form is the same: the messages of a stream share this one.
    #[prost(bytes = "bytes", tag = "1")]
    pub content_type: Bytes,
    #[prost(bytes = "bytes", tag = "2")]
    pub data: Bytes,
}

/// `google.cloud.aiplatform.v1beta1.ChatCompletionsRequest`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ChatCompletionsRequest {
    /// It neither authorizes nor routes the call.
    #[prost(string, tag = "1")]
    pub endpoint: String,
    #[prost(message, optional, tag = "2")]
    pub http_body: Option<HttpBody>,
}

type Messages = ProstCodec<HttpBody, ChatCompletionsRequest>;

#[derive(Clone)]
struct Vertex {
    app: Router,
    workers: Arc<WorkerRegistry>,
    max_payload_size: usize,
}

/// Puts the method in front of `app`, the HTTP app with its layers.
pub(super) fn mount(app: Router, workers: Arc<WorkerRegistry>, max_payload_size: usize) -> Router {
    let vertex = Vertex {
        app: app.clone(),
        workers,
        max_payload_size,
    };
    app.route(SERVICE, post(serve).with_state(vertex))
}

async fn serve(
    State(vertex): State<Vertex>,
    Path(method): Path<String>,
    request: Request,
) -> Response {
    let content_type = request.headers().get(header::CONTENT_TYPE);
    let format = content_type.and_then(|value| value.as_bytes().strip_prefix(GRPC.as_bytes()));
    // gRPC-Web frames its trailers another way.
    if format.is_none_or(|format| format.starts_with(b"-web")) {
        return StatusCode::UNSUPPORTED_MEDIA_TYPE.into_response();
    }
    if method != "ChatCompletions" {
        return Status::unimplemented(format!("{method} is not served")).into_http();
    }
    vertex
        .chat_completions(request)
        .await
        .unwrap_or_else(Status::into_http)
}

impl Vertex {
    async fn chat_completions(self, request: Request) -> Result<Response, Status> {
        let (mut parts, body) = request.into_parts();
        let deadline = deadline_of(&parts.headers)?;
        let encoding = match parts
            .headers
            .get("grpc-encoding")
            .map(HeaderValue::as_bytes)
        {
            None | Some(b"identity") => None,
            Some(b"gzip") => Some(CompressionEncoding::Gzip),
            Some(_) => return Err(Status::unimplemented("grpc-encoding is gzip or identity")),
        };

        parts.uri = Uri::from_static("/v1/chat/completions");
        // The app matches the chat route by itself, and its metrics name the route it matched.
        parts.extensions.remove::<MatchedPath>();
        for name in [
            "te",
            "grpc-encoding",
            "grpc-accept-encoding",
            "grpc-timeout",
        ] {
            parts.headers.remove(name);
        }
        parts.headers.remove(header::CONTENT_LENGTH);
        let json = HeaderValue::from_static("application/json");
        parts.headers.insert(header::CONTENT_TYPE, json);
        let unread = Arc::new(OnceLock::new());
        let body = self.clone().json_of(body, encoding, Arc::clone(&unread));
        let request = Request::from_parts(parts, body);

        let answered = within(deadline, self.app.oneshot(request)).await?;
        let (parts, body) = answered.unwrap_or_else(|never| match never {}).into_parts();
        let content_type = parts.headers.get(header::CONTENT_TYPE);
        let content_type = content_type
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        let events = names_event_stream(content_type);
        let content_type = Bytes::copy_from_slice(content_type.as_bytes());
        let headers = metadata_of(parts.headers);
        if !parts.status.is_success() {
            // The route knows only that it could not read the body.
            if let Some(unread) = unread.get() {
                return Err(Status::clone(unread));
            }
            let body = within(deadline, to_bytes(body, MAX_ERROR_BYTES)).await?;
            return Err(refusal(parts.status, headers, &body.unwrap_or_default()));
        }

        let messages = if events {
            let answer = Events {
                body: body.into_data_stream(),
                content_type,
                held: BytesMut::new(),
                deadline,
                failed: None,
                continued: false,
                closing: false,
                ended: false,
            };
            let messages = stream::unfold(answer, |mut answer| async move {
                let message = answer.next().await?;
                Some((message, answer))
            });
            messages.left_stream()
        } else {
            // A body of known size is in memory already; a worker's has the limit it has elsewhere.
            let known = body.size_hint().exact().unwrap_or_default();
            let known = usize::try_from(known).unwrap_or(usize::MAX);
            let data = within(deadline, to_bytes(body, known.max(self.max_payload_size))).await?;
            let data = data.map_err(|cut| Status::unavailable(cut.to_string()))?;
            stream::iter([Ok(HttpBody { content_type, data })]).right_stream()
        };
        let body = EncodeBody::new_server(
            Messages::default().encoder(),
            messages,
            None,
            SingleMessageCompressionOverride::default(),
            None,
        );
        let mut response = Response::new(Body::new(body));
        *response.headers_mut() = headers;
        let grpc = HeaderValue::from_static(GRPC);
        response.headers_mut().insert(header::CONTENT_TYPE, grpc);
        Ok(response)
    }

    /// The JSON in the call's one message. The route reads it as it reads any body: behind
    /// authentication and admission, and within the time a body may take.
    fn json_of(
        self,
        body: Body,
        encoding: Option<CompressionEncoding>,
        unread: Arc<OnceLock<Status>>,
    ) -> Body {
        let moved = Arc::new(AtomicBool::new(false));
        let moves = Arc::clone(&moved);
        let body = body.into_data_stream();
        let body = Body::from_stream(body.inspect(move |_| moves.store(true, Ordering::Relaxed)));
        let limit = self.max_payload_size.saturating_add(ENVELOPE_BYTES);
        let decoder = Messages::default().decoder();
        let mut call = Streaming::new_request(decoder, body, encoding, Some(limit));
        let read = async move {
            let message = call.message().await?.unwrap_or_default();
            if call.message().await?.is_some() {
                return Err(Status::invalid_argument(
                    "the call has more than one message",
                ));
            }
            debug!(endpoint = ?message.endpoint, "Vertex AI chat completions call");
            let body = message.http_body;
            let body = body.ok_or_else(|| Status::invalid_argument("http_body is missing"))?;
            Ok(self.with_only_model(body.data))
        };
        let mut read = Some(Box::pin(read));
        Body::from_stream(stream::poll_fn(move |cx| {
            let Some(reading) = &mut read else {
                return Poll::Ready(None);
            };
            match reading.as_mut().poll(cx) {
                Poll::Ready(json) => {
                    read = None;
                    Poll::Ready(Some(json.map_err(|status: Status| {
                        let refused = Status::invalid_argument(status.message());
                        unread.get_or_init(|| refused).clone()
                    })))
                }
                // An empty chunk tells the route's stall timer that the upload goes on.
                Poll::Pending if moved.swap(false, Ordering::Relaxed) => {
                    Poll::Ready(Some(Ok(Bytes::new())))
                }
                Poll::Pending => Poll::Pending,
            }
        }))
    }

    /// Names the gateway's only model in a request that names none: on a Vertex AI endpoint, the
    /// endpoint is the model. The parser needs the name to choose the vendor's rules. Every other
    /// byte stays, for the route to judge.
    fn with_only_model(&self, json: Bytes) -> Bytes {
        /// Tells a `null` from a field that is not there.
        fn stated<'de, D: Deserializer<'de>>(value: D) -> Result<Option<&'de RawValue>, D::Error> {
            Deserialize::deserialize(value).map(Some)
        }
        #[derive(Deserialize)]
        struct Named<'a> {
            #[serde(borrow, default, deserialize_with = "stated")]
            model: Option<&'a RawValue>,
        }
        let named = || {
            // Of the index's keys only the wildcard names no model: a third key means two models.
            if json.len() > self.max_payload_size || self.workers.indexed_model_count() > 2 {
                return None;
            }
            let request = serde_json::from_slice::<Named>(&json).ok()?;
            let stated = request.model.map(RawValue::get);
            let blank = |model| {
                serde_json::from_str::<Option<Cow<'_, str>>>(model)
                    .is_ok_and(|model| model.is_none_or(|model| model.trim().is_empty()))
            };
            if !stated.is_none_or(blank) {
                return None;
            }
            let mut models = self.workers.get_models();
            models.retain(|model| model != UNKNOWN_MODEL_ID);
            let [only] = models.as_slice() else {
                return None;
            };
            let only = serde_json::to_string(only).ok()?;
            Some(match stated {
                Some(blank) => {
                    let at = blank.as_ptr().addr() - json.as_ptr().addr();
                    let rest = &json[at + blank.len()..];
                    [&json[..at], only.as_bytes(), rest].concat()
                }
                None => {
                    let (open, rest) = json.split_at(memchr::memchr(b'{', &json)? + 1);
                    let empty = rest.trim_ascii_start().starts_with(b"}");
                    let comma: &[u8] = if empty { b"" } else { b"," };
                    [open, b"\"model\":", only.as_bytes(), comma, rest].concat()
                }
            })
        };
        named().map_or_else(|| json.clone(), Bytes::from)
    }
}

/// A stream of the route as the messages of the call, each of whole events.
struct Events {
    body: BodyDataStream,
    content_type: Bytes,
    held: BytesMut,
    deadline: Option<Instant>,
    failed: Option<Status>,
    /// What is read next begins within an event of which a part is out.
    continued: bool,
    /// The last event is out: `[DONE]`, or an error.
    closing: bool,
    ended: bool,
}

impl Events {
    async fn next(&mut self) -> Option<Result<HttpBody, Status>> {
        while !self.ended {
            let failure = match within(self.deadline, self.body.next()).await {
                Ok(Some(Ok(_))) if self.closing => continue,
                Ok(Some(Ok(chunk))) => {
                    let read = self.whole(chunk);
                    if read.is_empty() {
                        continue;
                    }
                    return Some(Ok(self.message(read)));
                }
                Ok(Some(Err(cut))) => Some(Status::unavailable(cut.to_string())),
                Ok(None) => None,
                Err(expired) => Some(expired),
            };
            self.ended = true;
            if !self.closing {
                self.failed = failure;
                let rest = self.held.split().freeze();
                if self.failed.is_none() && !rest.is_empty() {
                    return Some(Ok(self.message(rest)));
                }
            }
        }
        self.failed.take().map(Err)
    }

    /// The route's body ends by itself after its last event. One that a worker holds open does not
    /// hold the call, which has no other way to tell its client that the answer is complete.
    fn message(&mut self, mut events: Bytes) -> HttpBody {
        let ends = [&b"\n\n"[..], b"\r\n\r\n", b"\r\r"];
        let whole = ends.iter().any(|end| events.ends_with(end));
        let continued = std::mem::replace(&mut self.continued, !whole);
        if let Some((length, failed)) = last_event(&events, continued) {
            events.truncate(length);
            self.failed = failed;
            self.closing = true;
            let end = Instant::now() + END_WAIT;
            self.deadline = Some(self.deadline.map_or(end, |deadline| deadline.min(end)));
        }
        HttpBody {
            content_type: self.content_type.clone(),
            data: events,
        }
    }

    /// What can go out once `chunk` is in: the events that are whole, and an event past
    /// [`MAX_FRAME_BYTES`] as it comes.
    fn whole(&mut self, chunk: Bytes) -> Bytes {
        if self.held.is_empty() && chunk.ends_with(b"\n\n") {
            return chunk;
        }
        let from = self.held.len().saturating_sub(DELIMITER_OVERLAP);
        self.held.extend_from_slice(&chunk);
        let end = |from: usize| find_frame_end(&self.held, from).map(|(at, mark)| at + mark);
        let ready = match std::iter::successors(end(from), |ended| end(*ended)).last() {
            Some(ended) => ended,
            None if self.held.len() > MAX_FRAME_BYTES => self.held.len(),
            None => 0,
        };
        self.held.split_to(ready).freeze()
    }
}

/// What an answer holds under `error`: an OpenAI error, or whatever a worker puts there.
fn error_in(json: &[u8]) -> Option<Value> {
    #[derive(Deserialize)]
    struct ErrorBody<'a> {
        #[serde(borrow)]
        error: &'a RawValue,
    }
    let error = serde_json::from_slice::<ErrorBody>(json).ok()?.error.get();
    match serde_json::from_str(error) {
        Ok(Value::Null) => None,
        Ok(Value::String(message)) => Some(json!({ "message": message })),
        Ok(error @ Value::Object(_)) => Some(error),
        _ => Some(json!({ "message": error })),
    }
}

/// The status of a refused call: the code after `google/rpc/code.proto`, the fields of the OpenAI
/// error in an `ErrorInfo`, and `Retry-After` in a `RetryInfo`.
fn refusal(http: StatusCode, headers: HeaderMap, body: &[u8]) -> Status {
    let code = match http.as_u16() {
        401 => Code::Unauthenticated,
        403 => Code::PermissionDenied,
        404 => Code::NotFound,
        408 | 504 => Code::DeadlineExceeded,
        429 => Code::ResourceExhausted,
        501 => Code::Unimplemented,
        502 | 503 => Code::Unavailable,
        400..=499 => Code::InvalidArgument,
        _ => Code::Internal,
    };
    let error = error_in(body).unwrap_or_else(|| {
        let text = String::from_utf8_lossy(body);
        json!({ "message": format!("{http}: {text}") })
    });
    let after = headers.get(header::RETRY_AFTER);
    let after = after.and_then(|value| value.to_str().ok()?.parse().ok());
    status_of(
        code,
        &error,
        Some(http),
        after.map(Duration::from_secs),
        headers,
    )
}

/// The length of `events` up to the end of a stream's last one, `[DONE]` or an error, and the status
/// of that error. The first of them is no whole event where it is `continued`.
fn last_event(events: &[u8], continued: bool) -> Option<(usize, Option<Status>)> {
    let named = |mark: &[u8]| memmem::find(events, mark).is_some();
    if !named(b"[DONE]") && !named(b"\"error\"") {
        return None;
    }
    let mut length = 0;
    while length < events.len() {
        let start = length;
        length = find_frame_end(events, start).map_or(events.len(), |(at, mark)| at + mark);
        let event = std::str::from_utf8(&events[start..length]).ok();
        let event = event.filter(|_| start > 0 || !continued);
        // A stream may begin with a byte order mark.
        let event = event.and_then(|event| parse_block(event.trim_start_matches('\u{feff}')));
        let Some(event) = event else {
            continue;
        };
        if event.is_done() {
            return Some((length, None));
        }
        if let Some(error) = error_in(event.data.as_bytes()) {
            let code = match error["type"].as_str() {
                Some("invalid_request_error") => Code::InvalidArgument,
                Some("rate_limit_error") => Code::ResourceExhausted,
                Some("stream_error" | "overloaded_error") => Code::Unavailable,
                _ => Code::Internal,
            };
            let status = status_of(code, &error, None, None, HeaderMap::new());
            return Some((length, Some(status)));
        }
    }
    None
}

fn status_of(
    code: Code,
    error: &Value,
    http: Option<StatusCode>,
    retry_after: Option<Duration>,
    headers: HeaderMap,
) -> Status {
    let bounded = |mut text: String, most| {
        text.truncate(text.floor_char_boundary(most));
        text
    };
    let text = |name: &str| match error.get(name)? {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    };
    let field = |name| Some(bounded(text(name)?, MAX_FIELD));
    let reason = field("code").or_else(|| field("type"));
    let reason = reason.map_or_else(|| format!("{code:?}"), |reason| reason.to_uppercase());
    let message = text("message").unwrap_or_else(|| error.to_string());
    let message = bounded(message, MAX_MESSAGE);
    let fields = [
        ("code", field("code")),
        ("type", field("type")),
        ("param", field("param")),
        ("http_status", http.map(|status| status.as_str().to_owned())),
    ];
    let fields = fields.into_iter();
    let fields: HashMap<_, _> = fields
        .filter_map(|(name, value)| Some((name.to_owned(), value?)))
        .collect();
    let mut details = ErrorDetails::with_error_info(reason, "smg", fields);
    if retry_after.is_some() {
        details.set_retry_info(retry_after);
    }
    let metadata = MetadataMap::from_headers(headers);
    Status::with_error_details_and_metadata(code, message, details, metadata)
}

/// The route's headers that go out with the call: those that do not describe its HTTP body.
fn metadata_of(mut headers: HeaderMap) -> HeaderMap {
    for name in [
        header::CONTENT_TYPE,
        header::CONTENT_LENGTH,
        header::CONTENT_ENCODING,
        header::TRANSFER_ENCODING,
        header::CONNECTION,
    ] {
        headers.remove(name);
    }
    headers
}

fn deadline_of(headers: &HeaderMap) -> Result<Option<Instant>, Status> {
    let Some(value) = headers.get("grpc-timeout") else {
        return Ok(None);
    };
    let read = || {
        let (amount, unit) = value.to_str().ok()?.split_at(value.len().checked_sub(1)?);
        let unit = match unit {
            "H" => Duration::from_secs(3600),
            "M" => Duration::from_secs(60),
            "S" => Duration::from_secs(1),
            "m" => Duration::from_millis(1),
            "u" => Duration::from_micros(1),
            "n" => Duration::from_nanos(1),
            _ => return None,
        };
        Some(unit.saturating_mul(amount.parse().ok()?))
    };
    let timeout =
        read().ok_or_else(|| Status::invalid_argument("grpc-timeout is not a timeout"))?;
    Ok(Instant::now().checked_add(timeout))
}

async fn within<F: Future>(deadline: Option<Instant>, work: F) -> Result<F::Output, Status> {
    match deadline {
        Some(at) => timeout_at(at, work)
            .await
            .map_err(|_| Status::deadline_exceeded("grpc-timeout has passed")),
        None => Ok(work.await),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/server/vertex_grpc/tests.rs"]
mod tests;
