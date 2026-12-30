//! Request spans and the access log of the HTTP layer; the span stays open until the response body
//! ends, carried by the edge's `EdgeBody` and not entered per frame.

use std::{
    borrow::Cow,
    fmt::Write as _,
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{connect_info::ConnectInfo, Request},
    http::{header::USER_AGENT, HeaderMap, HeaderName},
    response::Response,
};
use opentelemetry::trace::TraceContextExt;
use tower::{Layer, Service};
use tower_http::{
    classify::ServerErrorsFailureClass,
    trace::{MakeSpan, OnFailure, OnRequest, OnResponse},
};
use tracing::{
    debug, error, field::Empty, info, info_span, instrument::Instrumented, warn, Instrument, Span,
};
use tracing_opentelemetry::OpenTelemetrySpanExt;

use super::{
    auth::fingerprint_of,
    duty::{Duty, DutyFuture},
    edge_body::BodyDuties,
    metrics::{matched_path_label, BodyProgress, CLIENT_CLOSED_REQUEST_STATUS},
    request_id::RequestId,
    request_start::{clock_now, RequestStarted},
    scheduler::HEADER_X_SMG_PREEMPTED,
};
#[cfg(feature = "gateway-api")]
use crate::gateway_api::listeners::ClientCertIdentity as GatewayClientCertIdentity;
use crate::{
    config::AccessLogField,
    observability::{
        cache_trace,
        metrics::{method_to_static_str, Metrics},
        otel_trace::{extract_trace_context_http, inject_trace_context_http, is_otel_enabled},
    },
    routers::{
        common::{
            attempt_ledger::UpstreamAnswer, overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
        },
        error::{extract_error_code_from_response, is_admission_refusal},
    },
    server::ClientCertIdentity,
};

/// Response-extension marker the probe handler attaches; [`ResponseLogger`] logs marked responses
/// at DEBUG, as their 503 is an expected state.
#[derive(Clone, Copy, Debug)]
pub struct ProbeResponse;

/// Marker for a refusal whose router already wrote its log line; [`ResponseLogger`] logs it at
/// DEBUG instead of a second line at ERROR.
#[derive(Clone, Copy, Debug)]
pub struct ReportedRefusal;

/// The optional fields of the access-log record, as `access_log_fields` selected them: none by
/// default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessLogFields(u16);

impl AccessLogFields {
    /// No optional field.
    pub const NONE: Self = Self(0);

    #[must_use]
    pub fn from_fields(fields: &[AccessLogField]) -> Self {
        fields
            .iter()
            .fold(Self::NONE, |set, field| Self(set.0 | Self::bit(*field)))
    }

    /// Every optional field.
    #[must_use]
    pub fn all() -> Self {
        Self::from_fields(&AccessLogField::ALL)
    }

    /// Whether `field` is selected.
    #[must_use]
    pub fn contains(self, field: AccessLogField) -> bool {
        self.0 & Self::bit(field) != 0
    }

    fn bit(field: AccessLogField) -> u16 {
        1 << (field as u16)
    }
}

/// In the request's extensions only while the tenant or key-id field is selected.
#[derive(Clone, Debug)]
pub struct AccessLogRecord {
    span: Span,
    fields: AccessLogFields,
}

impl AccessLogRecord {
    /// Records the caller's tenant on the request's span when the tenant field is selected.
    pub fn tenant(&self, tenant: &str) {
        if self.fields.contains(AccessLogField::Tenant) {
            self.span.record("tenant", tenant);
        }
    }

    /// The key is logged by its fingerprint, the first 16 hex digits of its SHA-256; the key itself
    /// never reaches the log.
    pub fn key_id(&self, key_hash: &[u8; 32]) {
        if self.fields.contains(AccessLogField::KeyId) {
            self.span
                .record("key_id", fingerprint_of(key_hash).as_str());
        }
    }
}

/// In bytes; a longer value is cut at a character boundary.
const HEADER_FIELD_MAX_BYTES: usize = 256;

static X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");
static ROUTED_WORKER_ID: HeaderName = HeaderName::from_static("x-smg-routed-worker-id");

fn header_field<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Option<Cow<'a, str>> {
    Some(bounded(String::from_utf8_lossy(
        headers.get(name)?.as_bytes(),
    )))
}

/// Joined with `", "` (RFC 9110 section 5.3): a proxy may add its own line rather than append, and
/// the record keeps every hop in order.
fn header_lines_field<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Option<Cow<'a, str>> {
    let mut lines = headers.get_all(name).iter();
    let mut text = String::from_utf8_lossy(lines.next()?.as_bytes());
    for line in lines {
        let joined = text.to_mut();
        joined.push_str(", ");
        joined.push_str(&String::from_utf8_lossy(line.as_bytes()));
    }
    Some(bounded(text))
}

fn bounded(text: Cow<'_, str>) -> Cow<'_, str> {
    if text.len() <= HEADER_FIELD_MAX_BYTES {
        return text;
    }
    let mut end = HEADER_FIELD_MAX_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    Cow::Owned(text[..end].to_owned())
}

fn record_request_fields(span: &Span, request: &Request, fields: AccessLogFields) {
    if fields == AccessLogFields::NONE {
        return;
    }
    if fields.contains(AccessLogField::ClientAddr) {
        if let Some(ConnectInfo(peer)) = request.extensions().get::<ConnectInfo<SocketAddr>>() {
            let mut address = String::with_capacity(48);
            let _ = write!(address, "{peer}");
            span.record("client_addr", address.as_str());
        }
    }
    if fields.contains(AccessLogField::ForwardedFor) {
        if let Some(value) = header_lines_field(request.headers(), &X_FORWARDED_FOR) {
            span.record("forwarded_for", value.as_ref());
        }
    }
    if fields.contains(AccessLogField::UserAgent) {
        if let Some(value) = header_field(request.headers(), &USER_AGENT) {
            span.record("user_agent", value.as_ref());
        }
    }
}

fn record_response_fields(
    span: &Span,
    response: &Response,
    fields: AccessLogFields,
    request_bytes: Option<&AtomicU64>,
    declared: Option<u64>,
) {
    if fields == AccessLogFields::NONE {
        return;
    }
    if fields.contains(AccessLogField::Worker) {
        if let Some(worker) = response
            .headers()
            .get(&ROUTED_WORKER_ID)
            .and_then(|value| value.to_str().ok())
        {
            span.record("worker", worker);
        }
    }
    if let Some(count) = request_bytes {
        span.record("request_bytes", count.load(Ordering::Relaxed));
    }
    if let Some(declared) = declared.filter(|_| fields.contains(AccessLogField::ResponseBytes)) {
        span.record("response_bytes", declared);
    }
}

struct CountedBody {
    inner: Body,
    count: Arc<AtomicU64>,
}

impl http_body::Body for CountedBody {
    type Data = <Body as http_body::Body>::Data;
    type Error = <Body as http_body::Body>::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let poll = Pin::new(&mut this.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &poll {
            if let Some(data) = frame.data_ref() {
                this.count.fetch_add(data.len() as u64, Ordering::Relaxed);
            }
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        http_body::Body::is_end_stream(&self.inner)
    }

    fn size_hint(&self) -> http_body::SizeHint {
        http_body::Body::size_hint(&self.inner)
    }
}

fn is_probe_path(path: &str) -> bool {
    matches!(path, "/health" | "/readiness" | "/liveness")
}

/// The span carries the path, never the query string, which may hold a credential; this is not
/// permission to route on query parameters or widen the field to the URI.
#[derive(Clone, Debug)]
pub struct RequestSpan;

impl<B> MakeSpan<B> for RequestSpan {
    fn make_span(&mut self, request: &Request<B>) -> Span {
        let parent_cx = extract_trace_context_http(request.headers());

        // `RequestLogger::on_request` records `request_id` from the outer `RequestIdLayer`.
        let span = info_span!(
            target: "smg::otel-trace",
            "http_request",
            method = %request.method(),
            path = %request.uri().path(),
            version = ?request.version(),
            request_id = Empty,
            trace_id = Empty,
            status_code = Empty,
            latency = Empty,
            error = Empty,
            otel.status_code = Empty,
            client_addr = Empty,
            forwarded_for = Empty,
            user_agent = Empty,
            tenant = Empty,
            key_id = Empty,
            request_bytes = Empty,
            response_bytes = Empty,
            response_bytes_sent = Empty,
            worker = Empty,
            client_cert_subject = Empty,
            client_cert_spiffe_uri = Empty,
            symphony.table = Empty,
            symphony.outcome = Empty,
            symphony.choice = Empty,
            symphony.reason = Empty,
            symphony.bytes = Empty,
            symphony.malformed_bytes = Empty,
            symphony.finish = Empty,
            module = "smg"
        );

        // 0.33 returns a Result; a missing/empty parent context is not actionable here.
        let _ = span.set_parent(parent_cx);
        record_trace_id(&span);
        span
    }
}

fn record_trace_id(span: &Span) {
    if !is_otel_enabled() {
        return;
    }
    let context = span.context();
    let span_ref = context.span();
    let span_context = span_ref.span_context();
    if span_context.is_valid() {
        span.record("trace_id", tracing::field::display(span_context.trace_id()));
    }
}

/// Writes the request's trace context on the response: `traceparent`, plus `tracestate` when it is
/// not empty.
pub fn trace_context_on_response(mut response: Response) -> Response {
    let headers = response.headers_mut();
    inject_trace_context_http(headers);
    // The propagator writes `tracestate` even when there is none to carry.
    if headers
        .get(&TRACESTATE)
        .is_some_and(|state| state.is_empty())
    {
        headers.remove(&TRACESTATE);
    }
    response
}

static TRACESTATE: HeaderName = HeaderName::from_static("tracestate");
static PARSER: HeaderName = HeaderName::from_static("x-smg-parser");

/// Returns a request mapper that drops `x-smg-cache-trace` unless `enabled` or
/// `SMG_CACHE_TRACE_HEADER=1`, so disabled gateways do not capture a trace they would strip.
pub(crate) fn debug_request_headers(enabled: bool) -> fn(Request) -> Request {
    if enabled || cache_trace::header_enabled() {
        |request| request
    } else {
        |mut request| {
            request.headers_mut().remove(cache_trace::REQUEST_HEADER);
            request
        }
    }
}

/// Returns a response mapper that strips `x-smg-parser` and, unless `enabled`, the headers that name
/// workers: the routed worker's ID, and the cache trace unless `SMG_CACHE_TRACE_HEADER=1` sends it.
pub fn debug_headers(enabled: bool) -> fn(Response) -> Response {
    if enabled {
        |mut response| {
            response.headers_mut().remove(&PARSER);
            response
        }
    } else {
        |mut response| {
            let headers = response.headers_mut();
            headers.remove(&PARSER);
            headers.remove(&ROUTED_WORKER_ID);
            if !cache_trace::header_enabled() {
                headers.remove(cache_trace::REQUEST_HEADER);
            }
            response
        }
    }
}

/// Records the request's ID and client-certificate identity on its span, counts it and logs its
/// start.
#[derive(Clone, Debug)]
pub struct RequestLogger;

impl<B> OnRequest<B> for RequestLogger {
    fn on_request(&mut self, request: &Request<B>, span: &Span) {
        let _enter = span.enter();

        if let Some(request_id) = request.extensions().get::<RequestId>() {
            span.record("request_id", request_id.0.as_str());
        }
        if let Some(identity) = request.extensions().get::<ClientCertIdentity>() {
            if !identity.subject.is_empty() {
                span.record("client_cert_subject", identity.subject.as_str());
            }
            if let Some(spiffe) = identity.spiffe_uri() {
                span.record("client_cert_spiffe_uri", spiffe);
            }
        }
        #[cfg(feature = "gateway-api")]
        if let Some(identity) = request.extensions().get::<GatewayClientCertIdentity>() {
            if !identity.subject.is_empty() {
                span.record("client_cert_subject", identity.subject.as_str());
            }
            if let Some(spiffe) = identity.spiffe_uri() {
                span.record("client_cert_spiffe_uri", spiffe);
            }
        }

        let method = method_to_static_str(request.method().as_str());
        let path = matched_path_label(request.extensions());
        Metrics::record_http_request(method, path);

        if is_probe_path(request.uri().path()) {
            debug!(
                target: "smg::request",
                "started processing request"
            );
        } else {
            info!(
                target: "smg::request",
                "started processing request"
            );
        }
    }
}

fn policy_refusal_code<B>(response: &Response<B>) -> Option<&str> {
    if !response.status().is_server_error()
        || response.extensions().get::<UpstreamAnswer>().is_some()
    {
        return None;
    }
    let code = extract_error_code_from_response(response);
    let preempted = !code.is_empty() && response.headers().contains_key(HEADER_X_SMG_PREEMPTED);
    (preempted || is_admission_refusal(code) || code == WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE)
        .then_some(code)
}

/// Records the response's status and latency on the request's span and logs the answer.
#[derive(Clone, Debug, Default)]
pub struct ResponseLogger;

impl<B> OnResponse<B> for ResponseLogger {
    fn on_response(self, response: &Response<B>, latency: Duration, span: &Span) {
        let status = response.status();
        let status_code = status.as_u16();

        span.record("status_code", status_code);
        span.record("latency", latency.as_micros() as u64);
        let policy_refusal = policy_refusal_code(response);
        // A 5xx policy refusal leaves the span status unset, against the HTTP server conventions: a
        // decision, not a failure.
        if status.is_server_error() && policy_refusal.is_none() {
            span.record("otel.status_code", "ERROR");
        }

        let _enter = span.enter();
        if response.extensions().get::<ProbeResponse>().is_some() {
            debug!(
                target: "smg::response",
                "finished probe request"
            );
        } else if response.extensions().get::<ReportedRefusal>().is_some() {
            // The refusing router wrote this refusal's line; a second one here, at ERROR
            // or WARN, would turn a retry loop into a log storm.
            debug!(
                target: "smg::response",
                "request refused; reported by the refusing router"
            );
        } else if let Some(error_code) = policy_refusal {
            warn!(
                target: "smg::response",
                error_code,
                "request refused by policy"
            );
        } else if status.is_server_error() {
            error!(
                target: "smg::response",
                "request failed with server error"
            );
        } else if status.is_client_error() {
            warn!(
                target: "smg::response",
                "request failed with client error"
            );
        } else {
            info!(
                target: "smg::response",
                "finished processing request"
            );
        }
    }
}

/// Logs only a body/stream error after the head went out; a 5xx status is already logged by
/// [`ResponseLogger`].
#[derive(Clone, Debug)]
pub struct StreamFailureLogger;

impl OnFailure<ServerErrorsFailureClass> for StreamFailureLogger {
    fn on_failure(&mut self, failure: ServerErrorsFailureClass, _latency: Duration, span: &Span) {
        match failure {
            ServerErrorsFailureClass::StatusCode(_) => {}
            ServerErrorsFailureClass::Error(error) => {
                span.record("otel.status_code", "ERROR");
                let _enter = span.enter();
                error!(
                    target: "smg::response",
                    error,
                    "response stream failed after the head was sent"
                );
            }
        }
    }
}

/// Creates the request-span layer for HTTP logging, which records the optional access-log
/// `fields`.
pub fn create_logging_layer(fields: AccessLogFields) -> RequestTraceLayer {
    RequestTraceLayer { fields }
}

/// Runs every request under its `http_request` span from [`RequestSpan`], logging its start with
/// [`RequestLogger`] and its answer with [`ResponseLogger`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestTraceLayer {
    fields: AccessLogFields,
}

impl<S> Layer<S> for RequestTraceLayer {
    type Service = RequestTraceService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RequestTraceService {
            inner,
            fields: self.fields,
        }
    }
}

/// Tower service of [`RequestTraceLayer`].
#[derive(Clone, Debug)]
pub struct RequestTraceService<S> {
    inner: S,
    fields: AccessLogFields,
}

impl<S> Service<Request> for RequestTraceService<S>
where
    S: Service<Request, Response = Response>,
{
    type Response = Response;
    type Error = S::Error;
    type Future = RequestTraceFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: Request) -> Self::Future {
        let span = RequestSpan.make_span(&request);
        let start = RequestStarted::current().unwrap_or_else(clock_now);
        let fields = self.fields;
        record_request_fields(&span, &request, fields);
        RequestLogger.on_request(&request, &span);
        if fields.contains(AccessLogField::Tenant) || fields.contains(AccessLogField::KeyId) {
            request.extensions_mut().insert(AccessLogRecord {
                span: span.clone(),
                fields,
            });
        }
        let mut request_bytes = None;
        if fields.contains(AccessLogField::RequestBytes) {
            let count = Arc::new(AtomicU64::new(0));
            let counted = Arc::clone(&count);
            request = request.map(|body| {
                Body::new(CountedBody {
                    inner: body,
                    count: counted,
                })
            });
            request_bytes = Some(count);
        }
        let close_log = ClientCloseLog::new(span.clone(), start, request_bytes.clone());
        let inner = {
            let _enter = span.enter();
            self.inner.call(request)
        };
        DutyFuture::new(
            inner.instrument(span.clone()),
            RecordDuty {
                span,
                start,
                fields,
                request_bytes,
                close_log,
            },
        )
    }
}

/// The future of [`RequestTraceService`]: the route's future run under the request's span, with a
/// [`RecordDuty`].
pub type RequestTraceFuture<F> = DutyFuture<Instrumented<F>, RecordDuty>;

/// What the request-span layer holds for one request until the route answers; it then logs the
/// response and hands the span to the response body.
pub struct RecordDuty {
    span: Span,
    start: Instant,
    fields: AccessLogFields,
    request_bytes: Option<Arc<AtomicU64>>,
    close_log: ClientCloseLog,
}

impl Duty for RecordDuty {
    fn answered<E>(self, answer: Result<Response, E>) -> Result<Response, E> {
        let Self {
            span,
            start,
            fields,
            request_bytes,
            mut close_log,
        } = self;
        let mut response = match answer {
            Ok(response) => response,
            Err(error) => {
                close_log.done();
                return Err(error);
            }
        };
        let progress = BodyProgress::new(&response);
        record_response_fields(
            &span,
            &response,
            fields,
            request_bytes.as_deref(),
            progress.declared(),
        );
        let head_at = clock_now();
        ResponseLogger.on_response(&response, head_at.saturating_duration_since(start), &span);
        close_log.head_sent();
        let count_bytes = fields.contains(AccessLogField::ResponseBytes);
        let end_line = count_bytes && progress.declared().is_none();
        BodyDuties::hand(&mut response, |duties| {
            duties.head_at = Some(head_at);
            duties.span = Some(SpanDuty {
                span,
                close_log,
                count_bytes,
                end_line,
            });
        });
        Ok(response)
    }
}

/// Also logged for a request the server dropped itself (a handler panic, a forced shutdown).
struct ClientCloseLog {
    span: Span,
    start: Instant,
    stage: Stage,
    request_bytes: Option<Arc<AtomicU64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    BeforeResponse,
    Streaming,
    Done,
}

impl ClientCloseLog {
    fn new(span: Span, start: Instant, request_bytes: Option<Arc<AtomicU64>>) -> Self {
        Self {
            span,
            start,
            stage: Stage::BeforeResponse,
            request_bytes,
        }
    }

    fn head_sent(&mut self) {
        self.stage = Stage::Streaming;
    }

    fn done(&mut self) {
        self.stage = Stage::Done;
    }

    /// Bytes go under `response_bytes_sent`: `response_bytes` may already hold the declared length,
    /// and the text format appends a second value rather than replacing it.
    fn client_closed(&mut self, bytes_sent: Option<u64>) {
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::BeforeResponse => {
                self.span
                    .record("status_code", CLIENT_CLOSED_REQUEST_STATUS);
                self.span
                    .record("latency", self.start.elapsed().as_micros() as u64);
                if let Some(count) = &self.request_bytes {
                    self.span
                        .record("request_bytes", count.load(Ordering::Relaxed));
                }
                let _enter = self.span.enter();
                info!(
                    target: "smg::response",
                    "client closed the connection before the response"
                );
            }
            Stage::Streaming => {
                if let Some(bytes) = bytes_sent {
                    self.span.record("response_bytes_sent", bytes);
                }
                let _enter = self.span.enter();
                info!(
                    target: "smg::response",
                    "client closed the connection before the response stream ended"
                );
            }
            Stage::Done => {}
        }
    }
}

impl Drop for ClientCloseLog {
    fn drop(&mut self) {
        self.client_closed(None);
    }
}

pub(crate) struct SpanDuty {
    span: Span,
    close_log: ClientCloseLog,
    count_bytes: bool,
    end_line: bool,
}

impl SpanDuty {
    pub(crate) fn ended(&mut self, bytes_sent: u64) {
        self.close_log.done();
        if std::mem::replace(&mut self.end_line, false) {
            self.span.record("response_bytes", bytes_sent);
            let _enter = self.span.enter();
            info!(
                target: "smg::response",
                "finished streaming the response"
            );
        }
    }

    pub(crate) fn unpolled(&mut self) {
        self.close_log.done();
    }

    pub(crate) fn failed(&mut self, error: &axum::Error, bytes_sent: u64) {
        if self.count_bytes {
            self.span.record("response_bytes_sent", bytes_sent);
        }
        StreamFailureLogger.on_failure(
            ServerErrorsFailureClass::Error(error.to_string()),
            Duration::ZERO,
            &self.span,
        );
        self.close_log.done();
    }

    pub(crate) fn client_closed(&mut self, bytes_sent: u64) {
        let bytes = self.count_bytes.then_some(bytes_sent);
        self.close_log.client_closed(bytes);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/logging/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/middleware/logging/client_closed_tests.rs"]
mod client_closed_tests;

#[cfg(test)]
#[path = "../../tests/unit/middleware/logging/field_tests.rs"]
mod field_tests;
