//! The engine clients' HTTP/2 channel: one primary connection per engine (plus
//! a lazy KV-event sibling), every call run over h2 from the task that makes it.
//!
//! Each gRPC client of this crate (`vllm_engine`, `sglang_scheduler`,
//! `tokenspeed_scheduler`, `trtllm_service`, `mlx_engine`, and the EPD
//! encode client `tokenspeed_encoder`) connects to its backend the same
//! way: accept either an `http://` or a `grpc://` endpoint, convert the
//! gRPC scheme to its HTTP equivalent, dial under a connect timeout, and
//! run every call over a [`Channel`] with the same keep-alive profile (and
//! a 4 MiB stream window on the KV-event sibling). This module centralises
//! that pipeline so adding a new engine, or tuning the transport profile,
//! touches one place instead of one per client.
//!
//! The channel is this crate's own `tower::Service` over h2's client
//! handle rather than tonic's `Channel`. tonic's fronts hyper's HTTP/2
//! client with a `tower::buffer::Buffer` (one worker task per connection,
//! an mpsc send and a oneshot per call), and hyper relays every request
//! through its dispatch task and a task spawned per request for the
//! response: five tasks and seven hand-offs per call, paid in instructions
//! and allocations on every engine call (not in context switches: the
//! hand-offs run in the runtime worker's LIFO slot). Here a call opens its
//! stream on the connection from the calling task, writes its body under
//! the stream's send window and awaits the response head; the connection's
//! one task (the socket, with the keep-alive pings, in `connection`)
//! wakes the call for the head and for every frame of the response body.
//! No task is spawned per call and nothing relays the answer, as the h2
//! crate is built to be used.

mod connection;
#[cfg(test)]
mod tests;

use std::{
    fmt,
    future::{poll_fn, Future},
    net::SocketAddr,
    pin::{pin, Pin},
    sync::{Arc, Mutex, PoisonError, Weak},
    task::{ready, Context, Poll, Waker},
    time::Duration,
};

use h2::{client, Reason, RecvStream, SendStream};
use http_body::Frame;
use smg_worker::worker::{EngineDial, GrpcPolicyRefusal, GrpcSendPolicy};
use tokio::sync::watch;
use tonic::{
    codegen::{
        http::{
            header::{HeaderName, HeaderValue, AUTHORIZATION, USER_AGENT},
            uri::{Authority, Uri},
            HeaderMap, Request, Response, Version,
        },
        Body as _, Bytes, Service,
    },
    Code, ConnectError,
};
use tracing::{debug, info};

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

static GRPC_STATUS: HeaderName = HeaderName::from_static("grpc-status");

/// Without its own bound, a dial to a black-holing peer sits in `SYN_SENT` until the kernel gives
/// up, about 127s with default `tcp_syn_retries`.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

const USER_AGENT_VALUE: &str = concat!("smg-grpc-client/", env!("CARGO_PKG_VERSION"));

/// A dead connection is re-dialled under the next call, one dial at a time; callers that find it
/// dead meanwhile share that dial's connection or failure.
#[derive(Clone)]
pub struct Channel {
    shared: Arc<Shared>,
    policy: Option<Arc<dyn GrpcSendPolicy>>,
}

/// The response's body: h2's receive stream as an HTTP body, each data frame's bytes released back
/// to the stream's window as it is read, the trailers last.
#[derive(Debug)]
pub struct RecvBody {
    stream: RecvStream,
    write: Option<BodyWrite>,
    end: Arc<End>,
}

impl Service<Request<tonic::body::Body>> for Channel {
    type Response = Response<RecvBody>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    /// Always ready because tonic's generated clients report a readiness error as `Unknown` without
    /// its source; a dead connection is re-dialled under the call.
    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<tonic::body::Body>) -> Self::Future {
        let (mut parts, body) = request.into_parts();
        let mut uri = self.shared.origin.clone().into_parts();
        uri.path_and_query = parts.uri.path_and_query().cloned();
        parts.uri = match Uri::from_parts(uri) {
            Ok(uri) => uri,
            Err(e) => return Box::pin(std::future::ready(Err(e.into()))),
        };
        parts.version = Version::HTTP_2;
        parts
            .headers
            .entry(USER_AGENT)
            .or_insert(HeaderValue::from_static(USER_AGENT_VALUE));
        if let Some(authorization) = &self.shared.authorization {
            parts.headers.insert(AUTHORIZATION, authorization.clone());
        }
        let request = Request::from_parts(parts, ());
        let ended = body.is_end_stream();
        let shared = Arc::clone(&self.shared);
        let policy = self.policy.clone();
        Box::pin(async move {
            let mut connection = shared.ready().await?;
            // A queued call or a retained client's Abort can outlive plaintext permission.
            if let Some(policy) = policy {
                policy.check().map_err(|reason| {
                    let mut status = tonic::Status::unavailable(reason);
                    status.set_source(Arc::new(GrpcPolicyRefusal(reason)));
                    status
                })?;
            }
            let (response, stream) = connection
                .requests
                .send_request(request, ended)
                .map_err(|e| connection.end.failure(e))?;
            exchange(response, stream, body, connection.end, ended).await
        })
    }
}

/// Connect a [`Channel`] to the given endpoint with the SMG-standard
/// keep-alive and HTTP/2 window profile applied, using
/// [`DEFAULT_CONNECT_TIMEOUT`].
///
/// The endpoint may use `http://` or `grpc://`; the gRPC scheme is
/// normalised to its HTTP equivalent before the URI is parsed. A userinfo in
/// the endpoint is not forwarded: every call's `:authority` is the host and
/// port. TLS endpoints are refused (see [`normalize_grpc_endpoint`] for the
/// scheme rewrite and the config validator for the refusal at start-up).
pub async fn connect_channel(
    endpoint: &str,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    connect_channel_with_timeout(endpoint, DEFAULT_CONNECT_TIMEOUT).await
}

/// Same as [`connect_channel`], but with an explicit connect timeout.
pub async fn connect_channel_with_timeout(
    endpoint: &str,
    connect_timeout: Duration,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    connect_channel_with(endpoint, connect_timeout, &EngineDial::default()).await
}

/// An empty key clears the header; an invalid key fails before dialing without exposing the key.
pub async fn connect_channel_with(
    endpoint: &str,
    connect_timeout: Duration,
    dial: &EngineDial,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    let channel = Channel::unconnected_with(endpoint, connect_timeout, dial)?;
    let s = &channel.shared;
    let conn =
        connection::connect(&s.origin, s.connect_timeout, s.stream_window, None, None).await?;
    s.publish(conn);
    Ok(channel)
}

/// Whether `status` is what tonic makes of a failure in the HTTP/2 layer
/// under a call, rather than an answer the worker gave: the connection went
/// away (a GOAWAY of either side, the one this client issues once too many
/// of its locally-reset streams received late frames included; the socket
/// failing or closed with the call in flight), the peer reset the stream
/// below gRPC, a protocol fault. tonic picks such a status's code from the
/// frame's reason (`ENHANCE_YOUR_CALM` reads as `RESOURCE_EXHAUSTED`, the
/// code of a worker's own capacity pushback; `PROTOCOL_ERROR` as `INTERNAL`,
/// the code of its own failure on a request; an I/O failure, which h2
/// reports with no reason, as `UNKNOWN`), so the code cannot tell the two
/// apart: the `h2::Error` in the status's source chain can. A status the
/// worker answered with (its trailers) carries no such source. Neither does
/// a dial the peer refuses or that times out (the channel's `UNAVAILABLE`
/// over the connect error, before any call was in flight), nor the
/// `UNAVAILABLE` "keep-alive timed out" of a connection this side dropped
/// for a pong that never came, as tonic answered it
/// ([`is_keep_alive_timeout`] tells that one).
///
/// The gateway's liveness asks a different question of the ends of its
/// polls and streams, whether the peer is reachable for work, and answers
/// it from the code alone (`worker::health::liveness::is_connection_code` in the
/// gateway crate); the two are not interchangeable.
pub fn is_transport_failure(status: &tonic::Status) -> bool {
    sources(status).any(|error| error.is::<h2::Error>())
}

/// A worker's own `UNAVAILABLE` never has the `KeepAliveTimeout` source, whatever its words.
pub fn is_keep_alive_timeout(status: &tonic::Status) -> bool {
    sources(status).any(|error| error.is::<KeepAliveTimeout>())
}

/// The `UNAVAILABLE` status of a call whose connection this side dropped at the keep-alive timeout,
/// which [`is_keep_alive_timeout`] recognizes.
#[must_use]
pub fn keep_alive_timeout_status() -> tonic::Status {
    let mut status = tonic::Status::unavailable("keep-alive timed out");
    status.set_source(Arc::new(KeepAliveTimeout));
    status
}

/// Only the local dial's policy can supply this source. An engine can send the same words.
pub fn policy_refusal(status: &tonic::Status) -> Option<&'static str> {
    sources(status).find_map(|error| {
        error
            .downcast_ref::<GrpcPolicyRefusal>()
            .map(|cause| cause.0)
    })
}

/// A worker can echo the gateway's credential in a refusal, including in stream trailers.
pub fn credential_refusal(code: Code) -> Option<&'static str> {
    matches!(code, Code::Unauthenticated | Code::PermissionDenied)
        .then_some("the worker refused the gateway's credentials")
}

fn redact_grpc_status(fields: &mut HeaderMap) -> bool {
    let Some(status) = fields.get(&GRPC_STATUS) else {
        return false;
    };
    if let Some(message) = credential_refusal(Code::from_bytes(status.as_bytes())) {
        fields.insert("grpc-message", HeaderValue::from_static(message));
        fields.remove("grpc-status-details-bin");
    }
    true
}

/// The words of a local dial or policy failure behind `status`, without the peer address the logs
/// keep; `None` when `status` has no such cause.
pub fn dial_failure_without_peer(status: &tonic::Status) -> Option<&str> {
    sources(status)
        .find_map(DialFailure::of)
        .map(DialFailure::without_peer)
        .or_else(|| policy_refusal(status))
}

/// The errors behind `status`, the nearest first.
fn sources(status: &tonic::Status) -> impl Iterator<Item = &(dyn std::error::Error + 'static)> {
    std::iter::successors(std::error::Error::source(status), |error| error.source())
}

/// Convert a `grpc://` or `grpcs://` endpoint to a tonic-compatible `http://` or `https://` URI;
/// any other endpoint comes back unchanged.
pub fn normalize_grpc_endpoint(endpoint: &str) -> String {
    match endpoint.split_once("://") {
        Some(("grpc", rest)) => format!("http://{rest}"),
        Some(("grpcs", rest)) => format!("https://{rest}"),
        _ => endpoint.to_string(),
    }
}

#[cfg(test)]
type TestResolver = Arc<dyn Fn(&Uri) -> std::io::Result<Vec<SocketAddr>> + Send + Sync>;

#[derive(Clone, Debug)]
struct SharedDialError(Arc<dyn std::error::Error + Send + Sync>);

impl SharedDialError {
    fn new(err: impl Into<BoxError>) -> Self {
        Self(Arc::from(err.into()))
    }
}

impl fmt::Display for SharedDialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl std::error::Error for SharedDialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

type DialRx = watch::Receiver<Option<Result<Connection, SharedDialError>>>;

fn unpoison<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) struct Shared {
    /// The `http://` origin: the scheme and authority of every call's URI.
    origin: Uri,
    /// The worker's API key as every call's `authorization` header, made
    /// once and marked sensitive (HPACK never indexes it, and its debug
    /// form holds no part of it); `None` for a worker that states no key.
    /// It replaces an `authorization` a call's own metadata carries: the
    /// worker's key is the channel's.
    authorization: Option<HeaderValue>,
    connect_timeout: Duration,
    stream_window: u32,
    primary: Option<Weak<Shared>>,
    peer: watch::Sender<Option<SocketAddr>>,
    /// The connection the clones share: the latest dial's, `None` before
    /// the first.
    live: Mutex<Option<Connection>>,
    /// Serialises dials; held inside the single-flight dial task.
    dial: Arc<tokio::sync::Mutex<()>>,
    /// Single-flight dial; survives caller cancellation and aborts when `Shared` drops.
    dialing: Mutex<Option<(DialRx, tokio::task::JoinHandle<()>)>>,
    #[cfg(test)]
    resolver: Option<TestResolver>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some((_, task)) = unpoison(&self.dialing).take() {
            task.abort();
        }
    }
}

struct ClearDialing(Option<Weak<Shared>>);

impl Drop for ClearDialing {
    fn drop(&mut self) {
        if let Some(shared) = self.0.take().and_then(|w| w.upgrade()) {
            *unpoison(&shared.dialing) = None;
        }
    }
}

impl Channel {
    /// A channel to `endpoint` that dials on its first call.
    #[cfg(test)]
    pub(crate) fn unconnected(endpoint: &str, connect_timeout: Duration) -> Result<Self, BoxError> {
        Self::unconnected_with(endpoint, connect_timeout, &EngineDial::default())
    }

    /// A channel to `endpoint` that dials on its first call, every call
    /// carrying the API key of `dial`.
    pub(crate) fn unconnected_with(
        endpoint: &str,
        connect_timeout: Duration,
        dial: &EngineDial,
    ) -> Result<Self, BoxError> {
        let key = checked_key(dial)?.map(Arc::as_ref);
        let shared = Shared::unconnected(endpoint, connect_timeout, key)?;
        Ok(Self::from_shared(shared, dial))
    }

    pub(crate) fn from_shared(shared: Arc<Shared>, dial: &EngineDial) -> Self {
        Self {
            shared,
            policy: dial.policy_guard().cloned(),
        }
    }

    pub(crate) fn peer(&self) -> String {
        peer_of(&self.shared.origin)
    }

    /// Builds a lazy sibling sharing origin, API key, connect timeout, and send policy, with
    /// its own connection, dial state, and `KV_EVENT_STREAM_WINDOW` bound to this channel's
    /// resolved peer. Each call creates a fresh `Shared` (a new TCP connection on first use),
    /// so callers must cache the result (e.g. via `OnceLock`).
    pub(crate) fn kv_event_sibling(&self) -> Self {
        let s = &self.shared;
        let primary = Some(s.primary.clone().unwrap_or_else(|| Arc::downgrade(s)));
        Self {
            shared: Arc::new(Shared {
                origin: s.origin.clone(),
                authorization: s.authorization.clone(),
                connect_timeout: s.connect_timeout,
                stream_window: connection::KV_EVENT_STREAM_WINDOW,
                primary,
                peer: watch::Sender::new(None),
                live: Mutex::new(None),
                dial: Arc::new(tokio::sync::Mutex::new(())),
                dialing: Mutex::new(None),
                #[cfg(test)]
                resolver: s.resolver.clone(),
            }),
            policy: self.policy.clone(),
        }
    }
}

/// `endpoint` as the origin of a channel's calls: a plain `http://` URI with
/// a host, the gRPC scheme normalised first, its authority the host and port
/// alone.
///
/// A userinfo written into a worker URL (`user:secret@host:port`) stays out
/// of the origin: `http` keeps it in the URI's authority and h2 writes that
/// authority whole into every request's `:authority`, a pseudo-header that
/// names the host and port and nothing else, so it is cut here, once, as the
/// origin is built. The host and port stay as the endpoint wrote them (an
/// IPv6 literal's brackets, a port left to the default).
///
/// `https://` (`grpcs://`) is refused: the channel speaks plain HTTP/2 over
/// TCP. tonic's channel carried its TLS code into the gateway binary (a
/// feature another crate of the workspace enables) but no root store to
/// validate an engine's certificate against, so no TLS endpoint ever
/// completed a validated handshake; the config validator refuses the scheme
/// at start-up now, and a TLS connector, when one is wanted, slots in under
/// `connection::connect_io`, which takes any socket.
fn origin_of(endpoint: &str) -> Result<Uri, BoxError> {
    let origin: Uri = normalize_grpc_endpoint(endpoint).parse()?;
    if origin.scheme_str() != Some("http") {
        return Err(format!(
            "{}: only plain http (grpc) endpoints are supported",
            peer_of(&origin)
        )
        .into());
    }
    let host_port = match origin.authority().map(|a| a.as_str().rsplit_once('@')) {
        None => return Err("the endpoint names no host".into()),
        Some(None) => return Ok(origin),
        Some(Some((_userinfo, host_port))) => host_port.parse::<Authority>()?,
    };
    let mut parts = origin.into_parts();
    parts.authority = Some(host_port);
    Ok(Uri::from_parts(parts)?)
}

const INVALID_KEY: &str = "the worker's API key is not a valid header value";

pub(crate) fn checked_key(dial: &EngineDial) -> Result<Option<&Arc<str>>, &'static str> {
    if dial.key_unsent() {
        return Err(INVALID_KEY);
    }
    Ok(dial.shared_api_key())
}

fn bearer(key: &str) -> Result<HeaderValue, BoxError> {
    // A field value ends in no space or tab (RFC 9113 8.2.1).
    if key.ends_with([' ', '\t']) {
        return Err(INVALID_KEY.into());
    }
    let mut value = HeaderValue::try_from(format!("Bearer {key}")).map_err(|_| INVALID_KEY)?;
    value.set_sensitive(true);
    Ok(value)
}

/// What the diagnostics call `origin`'s peer: host and port, never the
/// origin whole (a worker URL may carry userinfo, which no log line or
/// error gets).
fn peer_of(origin: &Uri) -> String {
    format!(
        "{}:{}",
        origin.host().unwrap_or_default(),
        origin.port_u16().unwrap_or(80)
    )
}

impl Shared {
    pub(crate) fn unconnected(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
    ) -> Result<Arc<Self>, BoxError> {
        Ok(Arc::new(Self {
            origin: origin_of(endpoint)?,
            authorization: key.map(bearer).transpose()?,
            connect_timeout,
            stream_window: connection::STREAM_WINDOW,
            primary: None,
            peer: watch::Sender::new(None),
            live: Mutex::new(None),
            dial: Arc::new(tokio::sync::Mutex::new(())),
            dialing: Mutex::new(None),
            #[cfg(test)]
            resolver: None,
        }))
    }

    fn live(&self) -> Option<Connection> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn peer_matches(&self, conn: &Connection) -> bool {
        self.primary
            .as_ref()
            .and_then(Weak::upgrade)
            .and_then(|p| *p.peer.borrow())
            .zip(conn.peer_addr)
            .is_none_or(|(a, b)| a == b)
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one a dial under the
    /// call gives.
    async fn ready(self: &Arc<Self>) -> Result<Connection, BoxError> {
        if let Some(mut live) = self.live().filter(|c| self.peer_matches(c)) {
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() && self.peer_matches(&live)
            {
                return Ok(live);
            }
        }
        let deadline = tokio::time::Instant::now().checked_add(self.connect_timeout);
        loop {
            let mut conn = resolve_dial(self.start_dial())
                .await
                .map_err(|e| ConnectError(Box::new(e)))?;
            if self.peer_matches(&conn) {
                let ready = poll_fn(|cx| conn.requests.poll_ready(cx)).await;
                if self.peer_matches(&conn) {
                    ready.map_err(|e| conn.end.failure(e))?;
                    return Ok(conn);
                }
            }
            if remaining_budget(deadline, self.connect_timeout).is_zero() {
                let err = DialFailure::timed_out(&peer_of(&self.origin), self.connect_timeout);
                return Err(ConnectError(err.into()).into());
            }
        }
    }

    fn start_dial(self: &Arc<Self>) -> Result<Connection, DialRx> {
        let mut dialing = unpoison(&self.dialing);
        if let Some(mut live) = self.live().filter(|c| self.peer_matches(c)) {
            let mut probe = Context::from_waker(Waker::noop());
            if !matches!(live.requests.poll_ready(&mut probe), Poll::Ready(Err(_))) {
                return Ok(live);
            }
        }
        if let Some((rx, _)) = dialing.as_ref() {
            return Err(rx.clone());
        }
        let (tx, rx) = watch::channel(None);
        let (weak, dial_lock) = (Arc::downgrade(self), Arc::clone(&self.dial));
        let timeout = self.connect_timeout;
        #[expect(
            clippy::disallowed_methods,
            reason = "single-flight dial bounded by connect_timeout; survives short caller deadlines and aborts on Shared::drop"
        )]
        let task = tokio::spawn(async move {
            let result_tx = tx;
            let mut clear = ClearDialing(Some(weak.clone()));
            let _guard = dial_lock.lock().await;
            let deadline = tokio::time::Instant::now().checked_add(timeout);
            loop {
                let result = dial_once(&weak, deadline).await;
                let Some(shared) = weak.upgrade() else {
                    return;
                };
                let mut slot = unpoison(&shared.dialing);
                let result = match result {
                    Ok(conn) if !shared.publish(conn.clone()) => {
                        if !remaining_budget(deadline, timeout).is_zero() {
                            drop(slot);
                            continue;
                        }
                        let err = DialFailure::timed_out(&peer_of(&shared.origin), timeout);
                        Err(SharedDialError::new(err))
                    }
                    other => other,
                };
                let _ = result_tx.send(Some(result));
                *slot = None;
                clear.0 = None;
                return;
            }
        });
        *dialing = Some((rx.clone(), task));
        Err(rx)
    }

    fn publish(&self, connection: Connection) -> bool {
        if !self.peer_matches(&connection) {
            return false;
        }
        let peer_addr = connection.peer_addr;
        let previous = self
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(connection);
        if let Some(addr) = peer_addr {
            self.peer
                .send_if_modified(|cur| cur.replace(addr) != Some(addr));
        }
        if previous.is_some() {
            info!(
                "re-dialled {} after its connection ended",
                peer_of(&self.origin)
            );
        }
        true
    }
}

fn remaining_budget(deadline: Option<tokio::time::Instant>, fallback: Duration) -> Duration {
    deadline.map_or(fallback, |d| {
        d.saturating_duration_since(tokio::time::Instant::now())
    })
}

async fn resolve_dial(started: Result<Connection, DialRx>) -> Result<Connection, SharedDialError> {
    let mut rx = match started {
        Ok(conn) => return Ok(conn),
        Err(rx) => rx,
    };
    rx.wait_for(Option::is_some)
        .await
        .ok()
        .and_then(|g| g.as_ref().cloned())
        .unwrap_or_else(|| Err(SharedDialError::new("dial task ended")))
}

async fn dial_once(
    weak: &Weak<Shared>,
    deadline: Option<tokio::time::Instant>,
) -> Result<Connection, SharedDialError> {
    let Some(s) = weak.upgrade() else {
        return Err(SharedDialError::new("dial task ended"));
    };
    let (origin, timeout, window) = (s.origin.clone(), s.connect_timeout, s.stream_window);
    let primary_dial = s
        .primary
        .as_ref()
        .and_then(Weak::upgrade)
        .map(|p| (p.start_dial(), p.peer.subscribe()));
    #[cfg(test)]
    let resolver = s.resolver.clone();
    drop(s);
    if let Some((started, mut rx)) = primary_dial {
        if let Some(mut addr) = resolve_dial(started).await?.peer_addr {
            loop {
                addr = (*rx.borrow()).unwrap_or(addr);
                let left = remaining_budget(deadline, timeout);
                if left.is_zero() {
                    return Err(SharedDialError::new(DialFailure::timed_out(&addr, timeout)));
                }
                let peer_watch = rx.clone();
                tokio::select! {
                    biased;
                    () = connection::wait_peer_change(&mut rx, addr) => {}
                    res = connection::connect(&origin, left, window, Some(vec![addr]), Some(peer_watch)) => {
                        if *rx.borrow() == Some(addr) {
                            return res.map_err(SharedDialError::new);
                        }
                    }
                }
            }
        }
    }
    #[cfg(test)]
    let addrs = resolver
        .as_ref()
        .map(|f| f(&origin))
        .transpose()
        .map_err(SharedDialError::new)?;
    #[cfg(not(test))]
    let addrs = None;
    connection::connect(&origin, timeout, window, addrs, None)
        .await
        .map_err(SharedDialError::new)
}

/// The write and the head are polled together so a peer that answers before reading the whole
/// request is heard.
async fn exchange(
    response: client::ResponseFuture,
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    end: Arc<End>,
    ended: bool,
) -> Result<Response<RecvBody>, BoxError> {
    let mut response = pin!(response);
    let mut write = (!ended).then(|| BodyWrite::new(stream, body));
    let head = poll_fn(|cx| {
        if let Some(pending) = &mut write {
            let written = Pin::new(pending).poll(cx);
            match written {
                Poll::Ready(Ok(()) | Err(Unwritten::Stream)) => write = None,
                Poll::Ready(Err(Unwritten::Body(e))) => return Poll::Ready(Err(e)),
                Poll::Pending => {}
            }
        }
        response.as_mut().poll(cx).map(Ok)
    })
    .await?
    .map_err(|e| end.failure(e))?;
    let (mut parts, stream) = head.into_parts();
    if redact_grpc_status(&mut parts.headers) || stream.is_end_stream() {
        write = None;
    }
    Ok(Response::from_parts(parts, RecvBody { stream, write, end }))
}

enum Unwritten {
    Body(BoxError),
    Stream,
}

fn stream_ended(error: impl fmt::Display) -> Unwritten {
    debug!("the request body was not written in full: {error}");
    Unwritten::Stream
}

/// h2 grants no capacity before writing the stream's HEADERS, so data handed over first goes out
/// with the HEADERS in one write.
const FIRST_DATA: usize = 16 * 1024;

#[derive(Debug)]
struct BodyWrite {
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    /// `Some(None)` means the frame being written is the body's last.
    next: Option<Option<Result<Frame<Bytes>, tonic::Status>>>,
    pending: Option<(Bytes, bool)>,
    started: bool,
}

impl BodyWrite {
    fn new(stream: SendStream<Bytes>, body: tonic::body::Body) -> Self {
        Self {
            stream,
            body,
            next: None,
            pending: None,
            started: false,
        }
    }

    fn poll_next_frame(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, tonic::Status>>> {
        match self.next.take() {
            Some(frame) => Poll::Ready(frame),
            None => Pin::new(&mut self.body).poll_frame(cx),
        }
    }
}

impl Future for BodyWrite {
    type Output = Result<(), Unwritten>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        loop {
            if let Some((data, end)) = &mut this.pending {
                if data.is_empty() {
                    this.stream
                        .send_data(Bytes::new(), *end)
                        .map_err(stream_ended)?;
                } else {
                    let granted = if this.started {
                        this.stream.reserve_capacity(data.len());
                        match ready!(this.stream.poll_capacity(cx)) {
                            Some(granted) => granted.map_err(stream_ended)?,
                            None => {
                                return Poll::Ready(Err(
                                    match ready!(this.stream.poll_reset(cx)) {
                                        Ok(reason) => stream_ended(h2::Error::from(reason)),
                                        Err(e) => stream_ended(e),
                                    },
                                ));
                            }
                        }
                    } else {
                        this.started = true;
                        FIRST_DATA
                    };
                    let piece = data.split_to(granted.min(data.len()));
                    let finished = data.is_empty();
                    this.stream
                        .send_data(piece, *end && finished)
                        .map_err(stream_ended)?;
                    if !finished {
                        continue;
                    }
                }
                let ended = *end;
                this.pending = None;
                if ended {
                    return Poll::Ready(Ok(()));
                }
            }
            match ready!(this.poll_next_frame(cx)) {
                None => this.pending = Some((Bytes::new(), true)),
                // The body failed, not the stream, so nothing of the peer's will end it and the
                // call resets it.
                Some(Err(e)) => {
                    this.stream.send_reset(Reason::CANCEL);
                    return Poll::Ready(Err(Unwritten::Body(e.into())));
                }
                Some(Ok(frame)) => match frame.into_data() {
                    Ok(data) => {
                        let last = match Pin::new(&mut this.body).poll_frame(cx) {
                            Poll::Ready(None) => true,
                            Poll::Ready(following) => {
                                this.next = Some(following);
                                false
                            }
                            Poll::Pending => false,
                        };
                        this.pending = Some((data, last));
                    }
                    Err(frame) => {
                        if let Ok(trailers) = frame.into_trailers() {
                            this.stream.send_trailers(trailers).map_err(stream_ended)?;
                            return Poll::Ready(Ok(()));
                        }
                    }
                },
            }
        }
    }
}

impl http_body::Body for RecvBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = &mut *self;
        if let Some(write) = &mut this.write {
            let written = Pin::new(write).poll(cx);
            match written {
                Poll::Ready(Ok(()) | Err(Unwritten::Stream)) => this.write = None,
                Poll::Ready(Err(Unwritten::Body(e))) => {
                    this.write = None;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Pending => {}
            }
        }
        if let Some(data) = ready!(this.stream.poll_data(cx)) {
            let data = data.map_err(|e| this.end.failure(e))?;
            this.stream
                .flow_control()
                .release_capacity(data.len())
                .map_err(|e| this.end.failure(e))?;
            return Poll::Ready(Some(Ok(Frame::data(data))));
        }
        match ready!(this.stream.poll_trailers(cx)).map_err(|e| this.end.failure(e))? {
            Some(mut trailers) => {
                redact_grpc_status(&mut trailers);
                Poll::Ready(Some(Ok(Frame::trailers(trailers))))
            }
            None => Poll::Ready(None),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.stream.is_end_stream()
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};

    /// Holds a connection, not a listener. A made-up scheme would be dialled as HTTP/2 instead.
    pub(crate) struct RefusedEndpoint {
        _connection: (TcpStream, TcpStream),
        pub(crate) url: String,
    }

    pub(crate) fn refused_endpoint() -> RefusedEndpoint {
        let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        let dialed = TcpStream::connect(addr).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        RefusedEndpoint {
            _connection: (dialed, accepted),
            url: format!("grpc://{addr}"),
        }
    }

    /// On Linux a listener whose accept queue is full drops the following SYNs, so a connect runs
    /// into its timeout.
    #[cfg(target_os = "linux")]
    pub(crate) struct BlackHoleEndpoint {
        _listener: tokio::net::TcpListener,
        _queued: Vec<tokio::net::TcpStream>,
        pub(crate) url: String,
    }

    #[cfg(target_os = "linux")]
    pub(crate) async fn black_hole_endpoint() -> BlackHoleEndpoint {
        let socket = tokio::net::TcpSocket::new_v4().expect("a TCP socket");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let address = socket.local_addr().expect("the bound address");
        let listener = socket.listen(1).expect("a listener");
        let mut queued = Vec::new();
        while let Ok(Ok(stream)) = tokio::time::timeout(
            std::time::Duration::from_millis(250),
            tokio::net::TcpStream::connect(address),
        )
        .await
        {
            queued.push(stream);
            assert!(
                queued.len() < 16,
                "the accept queue behind a backlog of one did not fill"
            );
        }
        BlackHoleEndpoint {
            _listener: listener,
            _queued: queued,
            url: format!("grpc://{address}"),
        }
    }
}
