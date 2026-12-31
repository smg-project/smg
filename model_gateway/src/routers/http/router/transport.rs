//! A reservation covers synchronous preparation and one gateway handoff. Upload and
//! response owners can outlive each other, but neither can authorize another send.

use std::{
    future::{poll_fn, Future},
    pin::{pin, Pin},
    sync::Arc,
    task::{Context, Poll},
};

use axum::{
    body::Body,
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        HeaderMap, HeaderValue, StatusCode,
    },
    response::Response,
};
use bytes::Bytes;
use futures_util::{Stream, TryStreamExt};
use http_body::{Body as HttpBody, Frame, SizeHint};
use http_body_util::{Empty, Full};
use reqwest::{multipart::Form, RequestBuilder};
use smg_worker::{
    http_dispatch::{HttpDispatchHandoff, HttpDispatchPermit},
    identity::{
        basic::{Worker, WorkerLoadGuard},
        endpoint::Endpoint,
    },
    metrics::writers::Metrics as WorkerMetrics,
};
use tracing::error;

use super::{
    binding::Fenced, buffer_transcription_response, convert_reqwest_error, header_utils,
    mark_non_retryable, placement, relay_transcription_stream, retry_after_error,
    send_with_stale_conn_retry, untraced, worker_reply, CancelTarget, CountAtSend, GuardedStream,
    HttpSelection, InferencePoolScope, Outbound, RelaySource, Router, SimpleRequest,
    StreamProgress, StreamRelayMode, TranscriptionAttempt, DATA_PARALLEL_RANK_HEADER,
    ROUTED_DP_RANK_OVERRIDE_HEADER,
};
use crate::{
    middleware::edge_body::BodyDuties,
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::STREAM_UPSTREAM_BODY_OVER,
        http::{
            answer_times::AnswerTimes, request_stream::CappedBodyStream, stream_failure::cause,
        },
    },
};

impl HttpSelection<Arc<dyn Worker>> {
    pub(super) async fn proxy_get(
        &self,
        router: &Router,
        endpoint: &str,
        scope: Option<&InferencePoolScope>,
        headers: Vec<(String, String)>,
    ) -> Response {
        let next;
        let (selection, handoff) = match self.reserve() {
            Ok(handoff) => (self, handoff),
            Err(fenced) => {
                if !self
                    .can_reselect(
                        &router.worker_registry,
                        super::UNKNOWN_MODEL_ID,
                        scope,
                        self.target(),
                    )
                    .await
                {
                    return fenced.response();
                }
                next = match router.first_worker_except(scope, Some(self.target())) {
                    Ok(selection) => selection,
                    Err(response) => return response,
                };
                match next.reserve() {
                    Ok(handoff) => (&next, handoff),
                    Err(fenced) => return fenced.response(),
                }
            }
        };
        let worker = selection.target();
        let outbound = match router.outbound_for(worker.as_ref(), &format!("/{endpoint}"), scope) {
            Ok(outbound) => outbound,
            Err(response) => return response,
        };
        let mut builder = outbound.client().get(outbound.url());
        // These public routes must never authenticate an anonymous caller with the worker key.
        for (name, value) in headers {
            if header_utils::should_forward_request_header(&name) {
                builder = builder.header(name, value);
            }
        }
        match execute_bodyless(selection, handoff, builder).await {
            Ok(head) => head
                .buffer_simple(router.max_payload_size, Some(worker.url()))
                .await
                .unwrap_or_else(|unread| unread),
            Err(e) => {
                error!(
                    worker = Endpoint::redacted_str(worker.url()),
                    endpoint,
                    "Failed to proxy GET request: {}",
                    cause(&e)
                );
                convert_reqwest_error(e)
            }
        }
    }
}

pub(super) enum BranchError {
    Fenced(Fenced),
    Failed(Response),
}

impl CancelTarget {
    pub(super) async fn send_simple(
        &self,
        router: &Router,
        request: &SimpleRequest<'_>,
        scope: Option<&InferencePoolScope>,
        endpoint: &str,
    ) -> Result<RegularUpstream, BranchError> {
        let worker = self.worker().as_ref();
        let prepare = || {
            let outbound = router.outbound_for(worker, &request.route, scope)?;
            request.build(&outbound, worker)
        };
        let result = match self {
            Self::Regular(selection) => {
                let handoff = selection.reserve().map_err(BranchError::Fenced)?;
                let builder = prepare().map_err(BranchError::Failed)?;
                execute_bodyless(selection, handoff, builder).await
            }
            Self::Decode(_) => {
                let builder = prepare().map_err(BranchError::Failed)?;
                send_with_stale_conn_retry(builder)
                    .await
                    .map(|response| RegularUpstream {
                        response,
                        drain: None,
                    })
            }
        };
        result.map_err(|e| {
            error!(
                worker = Endpoint::redacted_str(worker.url()),
                endpoint,
                "Failed to send request: {}",
                cause(&e)
            );
            BranchError::Failed(convert_reqwest_error(e))
        })
    }
}

async fn execute_bodyless(
    selection: &HttpSelection<Arc<dyn Worker>>,
    handoff: Option<HttpDispatchHandoff>,
    builder: RequestBuilder,
) -> Result<RegularUpstream, reqwest::Error> {
    let replay = builder.try_clone();
    let first = Reserved::build(builder, handoff)?;
    execute_retryable(first, || reserve_head(replay?, selection)).await
}

/// Shadow sends are best-effort, but must use the selection's registration
/// and keep its upload and response alive just like a live HTTP request.
pub(crate) struct CopyDispatch(HttpSelection<placement::Placed>);

impl CopyDispatch {
    pub(crate) fn bind(
        snapshot: &super::ModelWorkerSnapshot,
        placed: placement::Placed,
    ) -> Result<Self, &'static str> {
        super::bind_placement(snapshot, placed)
            .map(Self)
            .map_err(|_| "worker_changed")
    }

    pub(crate) fn placed(&self) -> &placement::Placed {
        self.0.target()
    }

    pub(crate) fn prepare(
        &self,
        builder: RequestBuilder,
        body: impl AsRef<[u8]> + Send + 'static,
    ) -> Result<impl Future<Output = Result<RegularUpstream, reqwest::Error>>, &'static str> {
        let handoff = self.0.reserve().map_err(|_| "worker_changed")?;
        let bytes = Bytes::from_owner(AttemptBytes {
            bytes: body,
            _permit: handoff.as_ref().map(HttpDispatchHandoff::fork_upload),
        });
        let builder = builder
            .header(CONTENT_LENGTH, bytes.len())
            .body(reqwest::Body::wrap(Full::new(bytes)));
        Ok(async move { execute_reserved(Reserved::build(builder, handoff)?, || {}).await })
    }
}

pub(super) struct Admitted<'a> {
    selection: &'a HttpSelection<placement::Placed>,
    handoff: Option<HttpDispatchHandoff>,
}

impl HttpSelection<placement::Placed> {
    pub(super) fn admit(&self) -> Result<Admitted<'_>, Fenced> {
        Ok(Admitted {
            selection: self,
            handoff: self.reserve()?,
        })
    }
}

impl<'a> Admitted<'a> {
    pub(super) fn placed(&self) -> &'a placement::Placed {
        self.selection.target()
    }

    pub(super) fn relay_source(&self, model_id: &str, route: &'static str) -> RelaySource {
        self.selection.relay_source(model_id, route)
    }

    pub(super) fn bind(
        self,
        router: &Router,
        route: &'static str,
        headers: Option<&'a HeaderMap>,
        scope: Option<&InferencePoolScope>,
    ) -> Result<BoundPost<'a>, Response> {
        let outbound = router
            .outbound_for(self.placed().worker().as_ref(), route, scope)
            .map_err(|mut response| {
                mark_non_retryable(&mut response);
                response
            })?;
        Ok(BoundPost {
            outbound,
            admitted: self,
            headers,
        })
    }
}

/// The first attempt and any transparent resend use the same validated client and URL.
pub(super) struct BoundPost<'a> {
    outbound: Outbound,
    admitted: Admitted<'a>,
    headers: Option<&'a HeaderMap>,
}

/// Only a configured shadow needs shared storage before the first send.
pub(super) enum Rendered {
    Private(Vec<u8>),
    Shared(Bytes),
}

impl BoundPost<'_> {
    pub(super) async fn send_serialized_request(
        self,
        router: &Router,
        body: Rendered,
        mode: StreamRelayMode,
        mut source: RelaySource,
        (guard, count): (&mut Option<WorkerLoadGuard>, CountAtSend),
    ) -> Response {
        let worker = self.admitted.placed().worker();
        let start = || {
            WorkerMetrics::record_worker_request(worker.as_ref());
            count.count();
            source.times = AnswerTimes::sent_now(source.route(), mode.hides_first_token);
        };
        let sent = match body {
            Rendered::Private(bytes) => self.send(bytes, start).await,
            Rendered::Shared(bytes) => self.send(bytes, start).await,
        };
        let upstream = match sent {
            Ok(sent) => sent,
            Err(e) => {
                source.cool_down_if_disconnected(&e);
                source.end_mirror("error");
                error!(worker_url = worker.redacted_url(), cause = %cause(&e), "Failed to send typed request");
                return convert_reqwest_error(e);
            }
        };
        upstream.forward(router, mode, source, guard).await
    }

    async fn send(
        self,
        body: impl AsRef<[u8]> + Into<Bytes> + Send + 'static,
        start: impl FnOnce(),
    ) -> Result<RegularUpstream, reqwest::Error> {
        let Self {
            outbound,
            headers,
            admitted: Admitted { selection, handoff },
        } = self;
        let worker = selection.target().worker();
        let head = |len: usize| {
            let builder = outbound
                .client()
                .post(outbound.url())
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(CONTENT_LENGTH, len);
            let mut builder =
                header_utils::apply_forwarded_request_headers(builder, headers, worker.api_key());
            // OpenAI and native SGLang routes read different rank headers.
            if let Some(rank) = worker.dp_rank() {
                let rank = rank.to_string();
                builder = builder
                    .header(DATA_PARALLEL_RANK_HEADER, &rank)
                    .header(ROUTED_DP_RANK_OVERRIDE_HEADER, rank);
            }
            builder
        };
        let builder = head(body.as_ref().len());
        start();
        // Only the retry future needs storage for the prepared request across the await.
        let send = {
            let mut first = Reserved::build(builder, handoff)?;
            let replay = first.attach_typed(body);
            execute_retryable(first, || {
                let bytes = replay?;
                let mut retry = reserve_head(head(bytes.len()), selection)?;
                *retry.request.body_mut() = Some(protected(bytes, retry.handoff.as_ref()).into());
                Some(retry)
            })
        };
        send.await
    }

    pub(super) async fn send_streamed(
        self,
        body: Body,
        limit: usize,
        progress: Arc<StreamProgress>,
        count: CountAtSend,
    ) -> Result<RegularUpstream, reqwest::Error> {
        let worker = self.admitted.placed().worker();
        let builder = self
            .outbound
            .client()
            .post(self.outbound.url())
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let builder =
            header_utils::apply_forwarded_request_headers(builder, self.headers, worker.api_key());
        WorkerMetrics::record_worker_request(worker.as_ref());
        count.count();
        let mut first = Reserved::build(builder, self.admitted.handoff)?;
        attach_capped(&mut first, body, limit, progress);
        execute_reserved(first, || {}).await
    }

    pub(super) async fn send_form(
        self,
        form: Form,
        start: impl FnOnce(),
        rebuild: impl FnOnce() -> Option<Form>,
    ) -> Result<RegularUpstream, reqwest::Error> {
        let Self {
            outbound,
            headers,
            admitted: Admitted { selection, handoff },
        } = self;
        let request = |form| {
            header_utils::apply_forwarded_request_headers(
                outbound.client().post(outbound.url()).multipart(form),
                headers,
                selection.target().worker().api_key(),
            )
        };
        let builder = request(form);
        start();
        let send = {
            let mut first = Reserved::build(builder, handoff)?;
            attach_opaque(&mut first);
            execute_retryable(first, || {
                let mut retry = reserve_head(request(rebuild()?), selection)?;
                attach_opaque(&mut retry);
                Some(retry)
            })
        };
        send.await
    }
}

/// Drop the request/response before its grant, even when abandoned without polling.
struct Reserved {
    request: reqwest::Request,
    client: reqwest::Client,
    handoff: Option<HttpDispatchHandoff>,
}

fn guarded_reply(
    response: reqwest::Response,
    drain: Option<&HttpDispatchPermit>,
) -> Response<impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static> {
    worker_reply(response)
        .map(|stream| GuardedStream::new(stream, drain.map(HttpDispatchPermit::fork)))
}

#[derive(Debug)]
pub(crate) struct RegularUpstream {
    response: reqwest::Response,
    drain: Option<HttpDispatchPermit>,
}

impl RegularUpstream {
    pub(crate) fn status(&self) -> StatusCode {
        self.response.status()
    }
    pub(crate) fn headers(&self) -> &HeaderMap {
        self.response.headers()
    }

    pub(crate) async fn chunk(&mut self) -> Result<Option<Bytes>, reqwest::Error> {
        self.response.chunk().await
    }

    pub(super) async fn buffer_simple(
        self,
        limit: usize,
        worker_url: Option<&str>,
    ) -> Result<Response, Response> {
        let Self { response, drain } = self;
        let status = response.status();
        let headers = header_utils::preserve_response_headers(response.headers());
        let response_url;
        let url = match worker_url {
            Some(url) => url,
            None => {
                response_url = response.url().clone();
                response_url.as_str()
            }
        };
        let answer =
            match Router::read_worker_body_capped(response.bytes_stream(), limit, url).await {
                Ok(bytes) => {
                    let mut answer = Response::new(Body::from(bytes));
                    *answer.status_mut() = status;
                    *answer.headers_mut() = headers;
                    answer
                }
                Err(unread) => return Err(at_edge(unread, drain)),
            };
        Ok(at_edge(answer, drain))
    }

    pub(super) async fn forward(
        self,
        router: &Router,
        mode: StreamRelayMode,
        source: RelaySource,
        guard: &mut Option<WorkerLoadGuard>,
    ) -> Response {
        let Self { response, drain } = self;
        let reply = guarded_reply(response, drain.as_ref().filter(|_| mode.is_stream));
        let answer = router
            .forward_worker_response(reply, mode, source, guard)
            .await;
        at_edge(answer, drain)
    }

    pub(super) async fn transcription(
        self,
        attempt: &TranscriptionAttempt<'_>,
        placed: &placement::Placed,
        guard: WorkerLoadGuard,
        limit: usize,
    ) -> Response {
        let Self { response, drain } = self;
        let answer = if attempt.is_stream {
            relay_transcription_stream(
                guarded_reply(response, drain.as_ref()),
                placed.worker(),
                placement::RequestEnd::of(&guard),
                guard,
                attempt.outcome.clone(),
                attempt.ledger.charges().clone(),
                attempt.start,
            )
        } else {
            let status = response.status();
            buffer_transcription_response(
                response,
                status,
                placed,
                limit,
                attempt.outcome,
                attempt.ledger,
                attempt.start,
            )
            .await
        };
        at_edge(answer, drain)
    }
}

fn at_edge(mut answer: Response, drain: Option<HttpDispatchPermit>) -> Response {
    if let Some(permit) = drain {
        BodyDuties::hold_for_delivery(&mut answer, permit.into());
    }
    answer
}

/// DATA can outlive the producer, even after a reset. Keep the permit in the
/// backing storage so slicing and cloning preserve ownership without copying.
struct AttemptBytes<T, P> {
    bytes: T,
    _permit: P,
}

impl<T: AsRef<[u8]>, P> AsRef<[u8]> for AttemptBytes<T, P> {
    fn as_ref(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}

fn protected<T: AsRef<[u8]> + Into<Bytes> + Send + 'static>(
    body: T,
    handoff: Option<&HttpDispatchHandoff>,
) -> Bytes {
    match handoff {
        Some(h) if !body.as_ref().is_empty() => Bytes::from_owner(AttemptBytes {
            bytes: body,
            _permit: h.fork_upload(),
        }),
        _ => body.into(),
    }
}

/// One gate fork per upload. The producer and every nonempty buffer share it;
/// no per-buffer gate lock, no assumption about the order buffers are released.
fn protect_chunk(bytes: Bytes, permit: &Arc<HttpDispatchPermit>) -> Bytes {
    if bytes.is_empty() {
        return bytes;
    }
    Bytes::from_owner(AttemptBytes {
        bytes,
        _permit: Arc::clone(permit),
    })
}

fn attach_capped(
    reserved: &mut Reserved,
    incoming: Body,
    limit: usize,
    progress: Arc<StreamProgress>,
) {
    let capped = CappedBodyStream::new(incoming.into_data_stream(), limit, progress);
    *reserved.request.body_mut() = Some(match &reserved.handoff {
        Some(handoff) => {
            let permit = Arc::new(handoff.fork_upload());
            reqwest::Body::wrap_stream(capped.map_ok(move |bytes| protect_chunk(bytes, &permit)))
        }
        None => reqwest::Body::wrap_stream(capped),
    });
}

fn attach_opaque(reserved: &mut Reserved) {
    let Some(handoff) = &reserved.handoff else {
        return;
    };
    let body = reserved.request.body_mut();
    if let Some(inner) = body.take() {
        *body = Some(reqwest::Body::wrap(GuardedUpload {
            inner,
            permit: Arc::new(handoff.fork_upload()),
        }));
    }
}

// Mapping arbitrary frames can invalidate a size hint. This wrapper changes only
// ownership, so keep the encoded multipart length, trailers and EOF intact.
struct GuardedUpload {
    inner: reqwest::Body,
    permit: Arc<HttpDispatchPermit>,
}

impl HttpBody for GuardedUpload {
    type Data = Bytes;
    type Error = reqwest::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let this = self.get_mut();
        Pin::new(&mut this.inner)
            .poll_frame(cx)
            .map_ok(|frame| frame.map_data(|bytes| protect_chunk(bytes, &this.permit)))
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

impl Reserved {
    fn build(
        builder: RequestBuilder,
        handoff: Option<HttpDispatchHandoff>,
    ) -> Result<Self, reqwest::Error> {
        let (client, request) = builder.build_split();
        Ok(Self {
            request: request?,
            client,
            handoff,
        })
    }

    /// Keep only unguarded bytes for replay. Large renderings go straight into the
    /// attempt owner, without an intermediate shared Bytes allocation.
    fn attach_typed<T: AsRef<[u8]> + Into<Bytes> + Send + 'static>(
        &mut self,
        body: T,
    ) -> Option<Bytes> {
        let handoff = self.handoff.as_ref();
        if body.as_ref().len() < STREAM_UPSTREAM_BODY_OVER {
            let source = body.into();
            *self.request.body_mut() = Some(protected(source.clone(), handoff).into());
            Some(source)
        } else {
            let bytes = protected(body, handoff);
            *self.request.body_mut() = Some(reqwest::Body::wrap(Full::new(bytes)));
            None
        }
    }
}

/// A failed rebuild or a closed gate cannot replace the first real transport error.
fn reserve_head<T>(builder: RequestBuilder, selection: &HttpSelection<T>) -> Option<Reserved> {
    let (client, request) = builder.build_split();
    Some(Reserved {
        request: request.ok()?,
        client,
        handoff: selection.reserve().ok()?,
    })
}

async fn execute_retryable(
    first: Reserved,
    rebuild: impl FnOnce() -> Option<Reserved>,
) -> Result<RegularUpstream, reqwest::Error> {
    let error = match execute_reserved(first, || {}).await {
        Ok(head) => return Ok(head),
        Err(error) => error,
    };
    let Some(retry) = retry_after_error(&error, Some(rebuild), || true).and_then(|build| build())
    else {
        return Err(error);
    };
    drop(error);
    execute_reserved(retry, || {
        Metrics::record_upstream_send_retry(metrics_labels::ROUTER_HTTP)
    })
    .await
}

fn execute_reserved(
    reserved: Reserved,
    on_start: impl FnOnce(),
) -> impl Future<Output = Result<RegularUpstream, reqwest::Error>> {
    let Reserved {
        mut request,
        client,
        handoff,
    } = reserved;
    // One admission authorizes one wire attempt. Reqwest's HTTP/2 NACK policy
    // can replay even an absent body. Give it only one-shot bodies, including
    // on the retry; only execute_retryable may use the saved replay source.
    // This also covers injected clients without changing policy for PD or providers.
    if handoff.is_some() {
        match request.body_mut() {
            slot @ None => *slot = Some(reqwest::Body::wrap(Empty::<Bytes>::new())),
            Some(body) if body.as_bytes().is_some() => {
                *body = reqwest::Body::wrap(std::mem::take(body));
            }
            Some(_) => {}
        }
    }
    // execute enters the service synchronously. Defer even that call to the untraced poll.
    poll_regular(
        async move { client.execute(request).await },
        handoff,
        on_start,
    )
}

async fn poll_regular(
    transport: impl Future<Output = Result<reqwest::Response, reqwest::Error>>,
    mut handoff: Option<HttpDispatchHandoff>,
    on_start: impl FnOnce(),
) -> Result<RegularUpstream, reqwest::Error> {
    let mut drain = None;
    // The pinned transport must drop before either guard, including on cancellation.
    let result = {
        let mut send = pin!(untraced(transport));
        on_start();
        poll_fn(|cx| {
            let polled = send.as_mut().poll(cx);
            if let Some(handoff) = handoff.take() {
                drain = Some(handoff.first_polled());
            }
            polled
        })
        .await
    };
    Ok(RegularUpstream {
        response: result?,
        drain,
    })
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/http/router/transport.rs"]
mod tests;
