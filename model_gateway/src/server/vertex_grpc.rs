//! Vertex AI's gRPC method `PredictionService.ChatCompletions`: an envelope around a request to
//! `/v1/chat/completions`. It comes off in front of the whole HTTP app and goes back around the
//! answer, so a call is authenticated, admitted, routed, counted and logged as that request is.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    future::Future,
    sync::{Arc, OnceLock},
    time::Duration,
};

use axum::{
    body::{to_bytes, Body, BodyDataStream},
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
use serde::Deserialize;
use serde_json::value::{to_raw_value, RawValue, Value};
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

use crate::routers::common::{
    snapshot::WorkerRegistry,
    sse_rechunk::{DELIMITER_OVERLAP, MAX_FRAME_BYTES},
};

const SERVICE: &str = "/google.cloud.aiplatform.v1beta1.PredictionService/{method}";
const GRPC: &str = "application/grpc";
const EVENTS: &str = "text/event-stream";

/// Room for the fields around the JSON, whose own size the app judges.
const ENVELOPE_BYTES: usize = 64 * 1024;
const MAX_ERROR_BYTES: usize = 1024 * 1024;
/// The characters of an answer that is no OpenAI error that a status message repeats.
const MAX_TEXT: usize = 1024;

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
        let mut codec = ProstCodec::<HttpBody, ChatCompletionsRequest>::default();
        let limit = self.max_payload_size.saturating_add(ENVELOPE_BYTES);
        let call = Streaming::new_request(codec.decoder(), body, encoding, Some(limit));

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
        let body = self.clone().json_of(call, Arc::clone(&unread));
        let request = Request::from_parts(parts, Body::from_stream(stream::once(body)));

        let answered = within(deadline, self.app.oneshot(request)).await?;
        let (parts, body) = answered.unwrap_or_else(|never| match never {}).into_parts();
        let content_type = parts.headers.get(header::CONTENT_TYPE);
        let content_type = content_type.and_then(|value| value.to_str().ok());
        let content_type = Bytes::copy_from_slice(content_type.unwrap_or_default().as_bytes());
        let headers = metadata_of(parts.headers);
        if !parts.status.is_success() {
            // The route knows only that it could not read the body.
            if let Some(unread) = unread.get() {
                return Err(Status::clone(unread));
            }
            let body = within(deadline, to_bytes(body, MAX_ERROR_BYTES)).await?;
            return Err(refusal(parts.status, headers, &body.unwrap_or_default()));
        }

        let answer = Answer {
            body: body.into_data_stream(),
            events: content_type.starts_with(EVENTS.as_bytes()),
            content_type,
            held: BytesMut::new(),
            deadline,
            failed: None,
            ended: false,
        };
        let messages = stream::unfold(answer, |mut answer| async move {
            let message = answer.next().await?;
            Some((message, answer))
        });
        let body = EncodeBody::new_server(
            codec.encoder(),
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
    async fn json_of(
        self,
        mut call: Streaming<ChatCompletionsRequest>,
        unread: Arc<OnceLock<Status>>,
    ) -> Result<Bytes, Status> {
        let read = async {
            let message = call.message().await?;
            call.trailers().await?;
            let message = message.unwrap_or_default();
            debug!(endpoint = ?message.endpoint, "Vertex AI chat completions call");
            let body = message.http_body;
            let body = body.ok_or_else(|| Status::invalid_argument("http_body is missing"))?;
            Ok(self.with_only_model(body.data))
        };
        read.await.map_err(|status: Status| {
            let refused = Status::invalid_argument(status.message());
            unread.get_or_init(|| refused).clone()
        })
    }

    /// Names the gateway's only model in a request that names none: on a Vertex AI endpoint, the
    /// endpoint is the model. The parser needs the name to choose the vendor's rules.
    fn with_only_model(&self, json: Bytes) -> Bytes {
        #[derive(Deserialize)]
        struct Named<'a> {
            #[serde(borrow, default)]
            model: Option<Cow<'a, str>>,
        }
        let unnamed = serde_json::from_slice::<Named>(&json)
            .is_ok_and(|request| request.model.is_none_or(|model| model.trim().is_empty()));
        if !unnamed {
            return json;
        }
        let mut models = self.workers.get_models();
        models.retain(|model| model != UNKNOWN_MODEL_ID);
        let named = || {
            let [only] = models.as_slice() else {
                return None;
            };
            let model = to_raw_value(only).ok()?;
            let mut request = serde_json::from_slice::<BTreeMap<&str, &RawValue>>(&json).ok()?;
            request.insert("model", &model);
            serde_json::to_vec(&request).ok()
        };
        named().map_or_else(|| json.clone(), Bytes::from)
    }
}

/// The route's answer as the messages of the call.
struct Answer {
    body: BodyDataStream,
    /// Server-sent events, of which a message holds whole ones. Any other answer is one message.
    events: bool,
    content_type: Bytes,
    held: BytesMut,
    deadline: Option<Instant>,
    failed: Option<Status>,
    ended: bool,
}

impl Answer {
    async fn next(&mut self) -> Option<Result<HttpBody, Status>> {
        while !self.ended {
            let read = match within(self.deadline, self.body.next()).await {
                Ok(Some(Ok(chunk))) => self.whole(chunk),
                Ok(Some(Err(cut))) => {
                    self.ended = true;
                    self.failed = Some(Status::unavailable(cut.to_string()));
                    Bytes::new()
                }
                Ok(None) => {
                    self.ended = true;
                    self.held.split().freeze()
                }
                Err(expired) => {
                    self.ended = true;
                    self.failed = Some(expired);
                    Bytes::new()
                }
            };
            if read.is_empty() {
                continue;
            }
            if self.events && self.failed.is_none() {
                self.failed = failure_in(&read);
            }
            return Some(Ok(HttpBody {
                content_type: self.content_type.clone(),
                data: read,
            }));
        }
        self.failed.take().map(Err)
    }

    /// What can go out once `chunk` is in: the events that are whole, and an event past
    /// [`MAX_FRAME_BYTES`] as it comes.
    fn whole(&mut self, chunk: Bytes) -> Bytes {
        if self.events && self.held.is_empty() && chunk.ends_with(b"\n\n") {
            return chunk;
        }
        let from = self.held.len().saturating_sub(DELIMITER_OVERLAP);
        self.held.extend_from_slice(&chunk);
        if !self.events {
            return Bytes::new();
        }
        let end =
            |mark: &[u8]| memmem::rfind(&self.held[from..], mark).map(|at| from + at + mark.len());
        let ready = match end(b"\n\n").max(end(b"\r\n\r\n")) {
            Some(ended) => ended,
            None if self.held.len() > MAX_FRAME_BYTES => self.held.len(),
            None => 0,
        };
        self.held.split_to(ready).freeze()
    }
}

#[derive(Default, Deserialize)]
struct ApiError {
    #[serde(default)]
    message: String,
    #[serde(default)]
    r#type: Option<String>,
    #[serde(default)]
    param: Option<String>,
    /// A text; some engines send a number.
    #[serde(default)]
    code: Option<Value>,
}

#[derive(Default, Deserialize)]
struct ErrorBody {
    error: ApiError,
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
    let mut error = serde_json::from_slice::<ErrorBody>(body)
        .unwrap_or_default()
        .error;
    if error.message.is_empty() {
        let text = String::from_utf8_lossy(body);
        error.message = format!(
            "{http}: {}",
            text.chars().take(MAX_TEXT).collect::<String>()
        );
    }
    let after = headers.get(header::RETRY_AFTER);
    let after = after.and_then(|value| value.to_str().ok()?.parse().ok());
    status_of(
        code,
        error,
        Some(http),
        after.map(Duration::from_secs),
        headers,
    )
}

/// The status of the error event among `events`: the call ends with it, after the event itself.
fn failure_in(events: &[u8]) -> Option<Status> {
    memmem::find(events, b"\"error\"")?;
    let lines = events.split(|byte| *byte == b'\n');
    let error = lines
        .filter_map(|line| line.strip_prefix(b"data:"))
        .find_map(|data| serde_json::from_slice::<ErrorBody>(data).ok())?
        .error;
    let code = match error.r#type.as_deref() {
        Some("invalid_request_error") => Code::InvalidArgument,
        Some("rate_limit_error") => Code::ResourceExhausted,
        Some("stream_error" | "overloaded_error") => Code::Unavailable,
        _ => Code::Internal,
    };
    Some(status_of(code, error, None, None, HeaderMap::new()))
}

fn status_of(
    code: Code,
    error: ApiError,
    http: Option<StatusCode>,
    retry_after: Option<Duration>,
    headers: HeaderMap,
) -> Status {
    let error_code = error.code.map(|code| match code {
        Value::String(text) => text,
        other => other.to_string(),
    });
    let reason = error_code.as_ref().or(error.r#type.as_ref());
    let reason = reason.map_or_else(|| format!("{code:?}"), |reason| reason.to_uppercase());
    let fields = [
        ("code", error_code),
        ("type", error.r#type),
        ("param", error.param),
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
    Status::with_error_details_and_metadata(code, error.message, details, metadata)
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
