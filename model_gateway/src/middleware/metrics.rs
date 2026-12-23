use std::{
    sync::Arc,
    task::{Context, Poll},
    time::Instant,
};

use axum::{
    body::{Body, Bytes},
    extract::{MatchedPath, Request},
    response::Response,
};
use http_body::Body as _;
use openai_protocol::validated::RejectionCode;
use tokio::task::futures::TaskLocalFuture;
use tower::{Layer, Service};

use super::{
    duty::{Duty, DutyFuture},
    edge_body::{BodyDuties, EdgeBody, PreemptStreamKind},
    request_start::{clock_now, RequestStarted},
};
use crate::{
    observability::{
        inflight_tracker::{InFlightGuard, InFlightRequestTracker},
        metrics::{method_to_static_str, Metrics},
    },
    routers::{
        error::{extract_error_code_from_response, HEADER_X_SMG_ERROR_CODE},
        grpc::utils::stream_failure::STREAM_ERROR_TYPE,
    },
};

/// An upstream's `X-SMG-Error-Code` header is never read, so forged codes cannot grow the label
/// set.
fn error_code_label(response: &Response) -> &str {
    let code = extract_error_code_from_response(response);
    if !code.is_empty() {
        return code;
    }
    response
        .extensions()
        .get::<RejectionCode>()
        .map_or("", |code| code.0.as_str())
}

/// The `status_code` label (nginx's 499) of a request whose client closed the connection before
/// the response completed.
pub const CLIENT_CLOSED_REQUEST_STATUS: u16 = 499;
pub const CLIENT_CLOSED_REQUEST_CODE: &str = "client_closed_request";

/// The `error_code` label of a response whose body failed after its head was sent, unless the head
/// already carried a gateway error code.
pub const BODY_FAILED_CODE: &str = STREAM_ERROR_TYPE;

/// An HTTP/1.1 server stops asking for frames once the declared length is out.
fn declared_body_length(response: &Response) -> Option<u64> {
    response
        .headers()
        .get(http::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.trim().parse().ok())
        .or_else(|| response.body().size_hint().exact())
}

/// The body has gone out in full at its last frame or once the bytes reach the declared length,
/// whether or not its trailing `None` is polled.
pub(crate) struct BodyProgress {
    declared: Option<u64>,
    sent: u64,
}

impl BodyProgress {
    pub(crate) fn new(response: &Response) -> Self {
        Self {
            declared: declared_body_length(response),
            sent: 0,
        }
    }

    pub(super) fn declared(&self) -> Option<u64> {
        self.declared
    }

    pub(super) fn sent(&self) -> u64 {
        self.sent
    }

    pub(crate) fn frame_out(&mut self, frame: &http_body::Frame<Bytes>, at_end: bool) -> bool {
        if let Some(data) = frame.data_ref() {
            self.sent = self.sent.saturating_add(data.len() as u64);
        }
        self.out_in_full(at_end)
    }

    pub(crate) fn out_in_full(&self, at_end: bool) -> bool {
        at_end || self.declared.is_some_and(|declared| self.sent >= declared)
    }
}

#[derive(Clone)]
pub struct HttpMetricsLayer {
    tracker: Arc<InFlightRequestTracker>,
}

impl HttpMetricsLayer {
    pub fn new(tracker: Arc<InFlightRequestTracker>) -> Self {
        Self { tracker }
    }
}

impl<S> Layer<S> for HttpMetricsLayer {
    type Service = HttpMetricsMiddleware<S>;

    fn layer(&self, inner: S) -> Self::Service {
        HttpMetricsMiddleware {
            inner,
            in_flight_request_tracker: self.tracker.clone(),
        }
    }
}

#[derive(Clone)]
pub struct HttpMetricsMiddleware<S> {
    inner: S,
    in_flight_request_tracker: Arc<InFlightRequestTracker>,
}

impl<S> Service<Request> for HttpMetricsMiddleware<S>
where
    S: Service<Request, Response = Response>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = HttpMetricsFuture<TaskLocalFuture<std::cell::Cell<RequestStarted>, S::Future>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request) -> Self::Future {
        let method = method_to_static_str(req.method().as_str());
        let path = PathLabel::of(req.extensions());
        let started = RequestStarted::now();
        let start = started.instant();

        let tracker = Arc::clone(&self.in_flight_request_tracker);
        let guard = tracker.track_from(start);
        Metrics::set_http_connections_active(tracker.len());
        let outcome = ResponseOutcome::pending(path);
        // Called here, not from the future, so no per-request clone of the stack inside is kept and
        // nothing boxes the route's future. Inner layers read the stamp in `call` and in polls.
        DutyFuture::new(
            started.scope(started.sync_scope(|| self.inner.call(req))),
            EdgeDuty {
                method,
                start,
                tracker,
                outcome,
                guard,
            },
        )
    }
}

/// The metrics layer's future: the route's future `F`, with an [`EdgeDuty`] that records the
/// request's metrics.
pub type HttpMetricsFuture<F> = DutyFuture<F, EdgeDuty>;

/// What the metrics layer holds for a request until the route answers.
pub struct EdgeDuty {
    method: &'static str,
    start: Instant,
    tracker: Arc<InFlightRequestTracker>,
    outcome: ResponseOutcome,
    guard: InFlightGuard,
}

impl Duty for EdgeDuty {
    fn answered<E>(self, answer: Result<Response, E>) -> Result<Response, E> {
        let Self {
            method,
            start,
            tracker,
            mut outcome,
            guard,
        } = self;
        let mut response = match answer {
            Ok(response) => response,
            Err(e) => {
                drop(guard);
                Metrics::set_http_connections_active(tracker.len());
                outcome.forget();
                return Err(e);
            }
        };

        outcome.head(&mut response);

        // The in-flight guard is held for the response body's lifetime: streaming handlers return
        // at once, and the guard is what `wait_for_drain()` and the age histogram observe.
        let progress = BodyProgress::new(&response);
        let duties = BodyDuties::take(&mut response);
        let preempt_stream = if duties.placed.is_some() {
            PreemptStreamKind::of(&response, outcome.path())
        } else {
            PreemptStreamKind::None
        };
        let head_at = duties.head_at.unwrap_or_else(clock_now);
        Metrics::record_http_duration(
            method,
            outcome.path(),
            head_at.saturating_duration_since(start),
        );
        let (parts, body) = response.into_parts();
        let body = Body::new(EdgeBody::new(
            body,
            guard,
            tracker,
            outcome,
            progress,
            duties,
            preempt_stream,
        ));
        Ok(Response::from_parts(parts, body))
    }

    fn unanswered(self) {
        let Self { tracker, guard, .. } = self;
        // Drop before reading len() so the gauge reflects the decrement.
        drop(guard);
        Metrics::set_http_connections_active(tracker.len());
    }
}

pub(super) struct ResponseOutcome {
    path: PathLabel,
    head: Option<(u16, String)>,
    recorded: bool,
}

impl ResponseOutcome {
    pub(super) fn pending(path: PathLabel) -> Self {
        Self {
            path,
            head: None,
            recorded: false,
        }
    }

    pub(super) fn path(&self) -> &str {
        self.path.as_str()
    }

    /// A request the extractors refused gets its `X-SMG-Error-Code` header here; their envelope
    /// names the code only in the body and an extension.
    pub(super) fn head(&mut self, response: &mut Response) {
        let code = error_code_label(response).to_owned();
        if !code.is_empty() && extract_error_code_from_response(response).is_empty() {
            if let Ok(value) = http::HeaderValue::from_str(&code) {
                response
                    .headers_mut()
                    .insert(HEADER_X_SMG_ERROR_CODE, value);
            }
        }
        self.head = Some((response.status().as_u16(), code));
    }

    pub(super) fn completed(&mut self) {
        if std::mem::replace(&mut self.recorded, true) {
            return;
        }
        if let Some((status_code, error_code)) = &self.head {
            Metrics::record_http_response(self.path.as_str(), *status_code, error_code);
        }
    }

    pub(super) fn body_failed(&mut self) {
        if std::mem::replace(&mut self.recorded, true) {
            return;
        }
        if let Some((status_code, error_code)) = &self.head {
            let error_code = if error_code.is_empty() {
                BODY_FAILED_CODE
            } else {
                error_code.as_str()
            };
            Metrics::record_http_response(self.path.as_str(), *status_code, error_code);
        }
    }

    pub(super) fn client_closed(&mut self) {
        if std::mem::replace(&mut self.recorded, true) {
            return;
        }
        Metrics::record_http_response(
            self.path.as_str(),
            CLIENT_CLOSED_REQUEST_STATUS,
            CLIENT_CLOSED_REQUEST_CODE,
        );
    }

    fn forget(&mut self) {
        self.recorded = true;
    }
}

impl Drop for ResponseOutcome {
    fn drop(&mut self) {
        // Still pending at drop: the request's future went away before the handler answered. It
        // counts as 499: a client that closed the connection, rarely a panic or a forced shutdown.
        self.client_closed();
    }
}

/// Labeling by raw request path would let attacker-controlled URIs create unbounded distinct
/// labels.
pub(super) fn matched_path_label(extensions: &http::Extensions) -> &str {
    extensions
        .get::<MatchedPath>()
        .map_or(UNMATCHED_PATH_LABEL, MatchedPath::as_str)
}

const UNMATCHED_PATH_LABEL: &str = "other";

#[derive(Clone, Debug)]
pub(super) enum PathLabel {
    Matched(MatchedPath),
    Static(&'static str),
}

impl PathLabel {
    pub(super) fn of(extensions: &http::Extensions) -> Self {
        extensions
            .get::<MatchedPath>()
            .cloned()
            .map_or(Self::Static(UNMATCHED_PATH_LABEL), Self::Matched)
    }

    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Matched(path) => path.as_str(),
            Self::Static(label) => label,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/metrics/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/middleware/metrics/client_closed_tests.rs"]
mod client_closed_tests;
