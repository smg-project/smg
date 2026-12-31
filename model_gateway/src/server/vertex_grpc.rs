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
    time::{Duration, SystemTime},
};

use axum::{
    body::{to_bytes, Body, BodyDataStream, HttpBody as _},
    extract::{MatchedPath, Request, State},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::any,
    Router,
};
use bytes::{Buf, Bytes, BytesMut};
use futures::{stream, StreamExt};
use memchr::memmem;
use openai_protocol::UNKNOWN_MODEL_ID;
use serde::{Deserialize, Deserializer};
use serde_json::{
    json,
    value::{RawValue, Value},
};
use smg_external_router::sse::{blank_lines, find_frame_boundary_from, parse_block};
use tokio::{
    runtime::{Handle, RuntimeFlavor},
    task::block_in_place,
    time::{timeout_at, Instant},
};
use tonic::{
    codec::{Codec, EncodeBody, SingleMessageCompressionOverride, Streaming},
    metadata::{AsciiMetadataValue, MetadataMap},
    Code, Status,
};
use tonic_prost::ProstCodec;
use tonic_types::{ErrorDetails, StatusExt};
use tower::ServiceExt;
use tracing::debug;

use crate::{
    middleware::sse_keepalive::names_event_stream, routers::common::snapshot::WorkerRegistry,
};

/// `google.cloud.aiplatform.<version>.PredictionService/<method>`: the versions of the API carry
/// the same messages. A path of two segments that names no such service is the app's.
const ROUTE: &str = "/{service}/{method}";
const PACKAGE: &str = "google.cloud.aiplatform.";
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
/// The JSON from which on the route's parser leaves the runtime's threads.
const LONG_JSON: usize = 8 * 1024 * 1024;
/// The most JSON that is searched for its model. A Vertex AI endpoint takes requests up to 10 MB.
const MOST_SEARCHED: usize = 16 * 1024 * 1024;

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
    app.route(ROUTE, any(serve).with_state(vertex))
}

async fn serve(State(vertex): State<Vertex>, mut request: Request) -> Response {
    let path = request.uri().path().strip_prefix('/').unwrap_or_default();
    let (service, method) = path.split_once('/').unwrap_or_default();
    if request.method() != Method::POST || !is_prediction_service(service) {
        // The app answers as if this route were not there, and its metrics name no route either.
        request.extensions_mut().remove::<MatchedPath>();
        let Ok(response) = vertex.app.oneshot(request).await;
        return response;
    }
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
        let encoding = parts.headers.get("grpc-encoding");
        if encoding.is_some_and(|encoding| encoding != "identity") {
            // `tonic` inflates a message in one go, and a small one can fill the whole payload limit.
            let mut refused = Status::unimplemented("a compressed message is not served");
            let served = AsciiMetadataValue::from_static("identity");
            refused
                .metadata_mut()
                .insert("grpc-accept-encoding", served);
            return Err(refused);
        }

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
        let body = self.clone().json_of(body, Arc::clone(&unread));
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
                body: Some(body.into_data_stream()),
                content_type,
                held: BytesMut::new(),
                searched: 0,
                limit: self.max_payload_size,
                deadline,
                begun: false,
                answered: false,
                end: None,
            };
            let messages = stream::try_unfold(answer, |mut answer| async move {
                let message = answer.next().await?;
                Ok::<_, Status>(message.map(|message| (message, answer)))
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
    fn json_of(self, body: Body, unread: Arc<OnceLock<Status>>) -> Body {
        let moved = Arc::new(AtomicBool::new(false));
        let moves = Arc::clone(&moved);
        let body = body.into_data_stream();
        let body = Body::from_stream(body.inspect(move |_| moves.store(true, Ordering::Relaxed)));
        let limit = self.max_payload_size.saturating_add(ENVELOPE_BYTES);
        let decoder = Messages::default().decoder();
        let mut call = Streaming::new_request(decoder, body, None, Some(limit));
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
            let json = body.data;
            if json.len() < LONG_JSON {
                return Ok(self.with_only_model(json));
            }
            Ok(set_apart(|| self.with_only_model(json)))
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
            let most = self.max_payload_size.min(MOST_SEARCHED);
            if json.len() > most || self.workers.indexed_model_count() > 2 {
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

/// A stream of the route as the messages of the call, an event each.
struct Events {
    /// `None` once it has ended.
    body: Option<BodyDataStream>,
    content_type: Bytes,
    /// What is read and not sent, and how far it was searched for the end of an event.
    held: BytesMut,
    searched: usize,
    limit: usize,
    deadline: Option<Instant>,
    begun: bool,
    /// An event with data is out: a keepalive has none.
    answered: bool,
    /// How the call ends, once its last event is out.
    end: Option<Result<(), Status>>,
}

impl Events {
    async fn next(&mut self) -> Result<Option<HttpBody>, Status> {
        if let Some(end) = self.end.take() {
            self.finish().await;
            return end.map(|()| None);
        }
        let Some(data) = self.event().await? else {
            // A preempted request can lose its answer behind the head of a 200.
            let cut = || Status::unavailable("the answer ended before its first event");
            return if self.answered { Ok(None) } else { Err(cut()) };
        };
        // A reader of the stream passes over a byte order mark at its very start alone.
        let begun = std::mem::replace(&mut self.begun, true);
        let mark: &[u8] = if begun { b"" } else { b"\xef\xbb\xbf" };
        let event = data.strip_prefix(mark).unwrap_or(&data);
        self.answered = self.answered || parse_block(&String::from_utf8_lossy(event)).is_some();
        self.end = end_after(event);
        let content_type = self.content_type.clone();
        Ok(Some(HttpBody { content_type, data }))
    }

    /// The next event with the blank line that ends it, or what a body that ends has left.
    async fn event(&mut self) -> Result<Option<Bytes>, Status> {
        loop {
            let blank = blank_lines(&self.held);
            if blank > 0 {
                self.held.advance(blank);
                self.begun = true;
            }
            let found = find_frame_boundary_from(&self.held, self.searched);
            // A line ending that comes last may begin the blank line, so it does not count yet.
            let length = found.map_or_else(|searched| searched, |(length, _)| length);
            if length > self.limit {
                return Err(Status::unavailable("a worker's event is too large"));
            }
            if let Ok((_, blank)) = found {
                self.searched = 0;
                return Ok(Some(self.held.split_to(length + blank).freeze()));
            }
            self.searched = length;

            let Some(body) = &mut self.body else {
                return Ok(None);
            };
            let Some(chunk) = within(self.deadline, body.next()).await? else {
                self.body = None;
                let rest = self.held.split().freeze();
                return Ok((!rest.is_empty()).then_some(rest));
            };
            let chunk = chunk.map_err(|cut| Status::unavailable(cut.to_string()))?;
            // Most events come in a chunk of their own, which goes on as it is.
            let is_event = || {
                let end = find_frame_boundary_from(&chunk, 0);
                blank_lines(&chunk) == 0
                    && end.is_ok_and(|(length, blank)| length + blank == chunk.len())
            };
            if self.held.is_empty() && chunk.len() <= self.limit && is_event() {
                return Ok(Some(chunk));
            }
            self.held.extend_from_slice(&chunk);
        }
    }

    /// The route's body ends by itself after its last event. One that a worker holds open does not
    /// hold the call, which has no other way to tell its client that the answer is complete.
    async fn finish(&mut self) {
        let end = Instant::now() + END_WAIT;
        let end = self.deadline.map_or(end, |deadline| deadline.min(end));
        if let Some(body) = &mut self.body {
            while let Ok(Some(Ok(_))) = within(Some(end), body.next()).await {}
        }
    }
}

fn is_prediction_service(service: &str) -> bool {
    let version = service.strip_prefix(PACKAGE);
    let version = version.and_then(|rest| rest.strip_suffix(".PredictionService"));
    // The parts of a package's name are identifiers, which start with a letter.
    version.is_some_and(|version| {
        let version_char = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
        let first = version.as_bytes().first();
        first.is_some_and(u8::is_ascii_lowercase) && version.bytes().all(version_char)
    })
}

/// What an answer holds under `error`, an OpenAI error or whatever a worker puts there, or the
/// answer itself where it calls itself an error, as SGLang and vLLM write theirs.
fn error_in(json: &[u8]) -> Option<Value> {
    #[derive(Deserialize)]
    struct Said<'a> {
        #[serde(borrow, default)]
        error: Option<&'a RawValue>,
        #[serde(borrow, default)]
        object: Option<&'a RawValue>,
    }
    let said = serde_json::from_slice::<Said>(json).ok()?;
    let error = said.error.map(RawValue::get);
    // What every client reads as no error.
    let error = error.filter(|error| !matches!(*error, "false" | "0" | "\"\""));
    let itself = || {
        let object: String = serde_json::from_str(said.object?.get()).ok()?;
        (object == "error").then_some(str::from_utf8(json).ok()?)
    };
    let error = error.or_else(itself)?;
    match serde_json::from_str(error) {
        Ok(Value::String(message)) => Some(json!({ "message": message })),
        Ok(error @ Value::Object(_)) => Some(error),
        _ => Some(json!({ "message": error })),
    }
}

/// The code that `google/rpc/code.proto` gives an HTTP status.
fn code_of(http: u16) -> Code {
    match http {
        401 => Code::Unauthenticated,
        403 => Code::PermissionDenied,
        404 => Code::NotFound,
        408 | 504 => Code::DeadlineExceeded,
        409 => Code::Aborted,
        429 => Code::ResourceExhausted,
        499 => Code::Cancelled,
        501 => Code::Unimplemented,
        502 | 503 => Code::Unavailable,
        400..=499 => Code::InvalidArgument,
        _ => Code::Internal,
    }
}

/// The status of a refused call, with the fields of the OpenAI error in an `ErrorInfo` and
/// `Retry-After` in a `RetryInfo`.
fn refusal(http: StatusCode, headers: HeaderMap, body: &[u8]) -> Status {
    let code = code_of(http.as_u16());
    let error = error_in(body).unwrap_or_else(|| {
        let text = String::from_utf8_lossy(body);
        json!({ "message": format!("{http}: {text}") })
    });
    let after = headers.get(header::RETRY_AFTER);
    let after = after.and_then(|value| retry_after(value.to_str().ok()?));
    status_of(code, &error, Some(http), after, headers)
}

/// The time that a `Retry-After` tells, by a number of seconds or by a date.
fn retry_after(value: &str) -> Option<Duration> {
    if let Ok(seconds) = value.parse() {
        return Some(Duration::from_secs(seconds));
    }
    let date = httpdate::parse_http_date(value).ok()?;
    Some(date.duration_since(SystemTime::now()).unwrap_or_default())
}

/// How a stream ends after `event`, if that is its last one: `[DONE]`, or an error.
fn end_after(event: &[u8]) -> Option<Result<(), Status>> {
    let has = |mark: &[u8]| memmem::find(event, mark).is_some();
    // JSON may spell the letters of a key as escapes.
    if !has(b"[DONE]") && !has(b"\"error\"") && !has(b"\\u00") {
        return None;
    }
    let event = String::from_utf8_lossy(event);
    let event = parse_block(&event)?;
    if event.is_done() {
        return Some(Ok(()));
    }
    let error = error_in(event.data.as_bytes())?;
    let code = match error["type"].as_str() {
        Some("invalid_request_error") => Code::InvalidArgument,
        Some("rate_limit_error") => Code::ResourceExhausted,
        Some("stream_error" | "overloaded_error") => Code::Unavailable,
        // SGLang and vLLM put the HTTP status there.
        _ => match error["code"].as_u64().map(u16::try_from) {
            Some(Ok(http @ 400..=599)) => code_of(http),
            _ => Code::Internal,
        },
    };
    let status = status_of(code, &error, None, None, HeaderMap::new());
    Some(Err(status))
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
    let named = |code: &String| code.parse::<u64>().is_err();
    let reason = field("code").filter(named).or_else(|| field("type"));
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

/// The route's headers that go out with the call: those that describe neither its HTTP body nor a
/// gRPC call, which this one is not to its worker.
fn metadata_of(mut headers: HeaderMap) -> HeaderMap {
    for name in [
        "content-type",
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "grpc-status",
        "grpc-message",
        "grpc-status-details-bin",
        "grpc-encoding",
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

/// Runs `work` here; a multi-thread runtime moves the thread's other tasks to another one. A job of
/// the blocking pool would outlive a call that is dropped.
fn set_apart<T>(work: impl FnOnce() -> T) -> T {
    match Handle::current().runtime_flavor() {
        RuntimeFlavor::MultiThread => block_in_place(work),
        _ => work(),
    }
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
