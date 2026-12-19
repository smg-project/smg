//! The engine clients' HTTP/2 channel: one connection per engine, every call
//! run over h2 from the task that makes it.
//!
//! Each gRPC client of this crate (`vllm_engine`, `sglang_scheduler`,
//! `tokenspeed_scheduler`, `trtllm_service`, `mlx_engine`, and the EPD
//! encode client `tokenspeed_encoder`) connects to its backend the same
//! way: accept either an `http://` or a `grpc://` endpoint, convert the
//! gRPC scheme to its HTTP equivalent, dial under a connect timeout, and
//! run every call over a [`Channel`] with the same keep-alive and window
//! profile. This module centralises that pipeline so adding a new engine,
//! or tuning the transport profile, touches one place instead of one per
//! client.
//!
//! An `https://` or `grpcs://` endpoint is dialled under TLS 1.3 with this
//! side's certificate, by the dial the process set ([`set_tls_dial`]) or the
//! one the caller hands over ([`connect_channel_with_tls`]). The engine's
//! certificate is checked by that dial's rules, at the handshake and again
//! whenever the rules change: a connection whose engine no longer passes is
//! closed by this side, and the calls on it end `UNAVAILABLE` with the
//! reason ([`peer_refusal`]).
//!
//! A connection this side opened under a certificate it has since replaced
//! is retired: the calls in flight on it finish, and the calls after them
//! move to a connection dialled under the new certificate. An engine may
//! not admit the new certificate yet, while it still serves the connection
//! of before. So a call waits for no such dial: it keeps to that
//! connection, and starts the dial in a task of its own
//! (`Shared::dial_beside_the_calls`). The calls move once a dial passes.
//! After one that fails, a later call starts the next, five seconds or
//! more after the start of the one before.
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
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, PoisonError, RwLock,
    },
    task::{ready, Context, Poll, Waker},
    time::Duration,
};

use h2::{client, Reason, RecvStream, SendStream};
use http_body::Frame;
use smg_peer_tls::{Connector, Peer, Refusal};
use smg_worker::worker::{EngineDial, GrpcSendPolicy};
use tokio::time::Instant;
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
use tracing::{debug, info, warn};

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// The status header a trailers-only response carries in its head; a static
/// name, so the per-response check does not parse the key.
static GRPC_STATUS: HeaderName = HeaderName::from_static("grpc-status");

/// Default ceiling on a single TCP connect attempt.
///
/// Without a bound of its own, a dial to a black-holing peer (SYN dropped
/// rather than refused, a pod IP whose container is not listening yet) sits
/// in `SYN_SENT` until the kernel gives up: `net.ipv4.tcp_syn_retries`
/// defaults to 6, i.e. ~127s. Bounding the attempt here keeps those sockets
/// from accumulating faster than they drain. Matches the upstream HTTP
/// client's connect timeout in `AppContext`.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// The `user-agent` of every call, in place of the one tonic's channel
/// wrote: engines log it with the request.
const USER_AGENT_VALUE: &str = concat!("smg-grpc-client/", env!("CARGO_PKG_VERSION"));

/// One HTTP/2 connection to an engine, shared by every clone of the channel.
///
/// A call opens its stream on the connection from the task that makes it,
/// writes the request body under the stream's send window (a one-message
/// body, which every call of this crate has, is one DATA frame that ends the
/// stream) and awaits the response head; the connection's task wakes it for
/// the head and the body hands tonic every frame as the socket task reads
/// it. No task is spawned per call and nothing relays the answer.
///
/// A connection that died (the peer went away, a GOAWAY, a keep-alive ping
/// unanswered) fails the calls in flight on it and is re-dialled under the
/// next call: one dial at a time, and the callers that find the connection
/// dead meanwhile wait for that dial and share its connection, or its
/// failure, so N callers on a dead engine cost one dial, not N, and one
/// connect timeout, not N, when the engine black-holes. The gateway caches
/// a worker's client once, so this is the client's only recovery.
#[derive(Clone)]
pub struct Channel {
    shared: Arc<Shared>,
    policy: Option<Arc<dyn GrpcSendPolicy>>,
}

/// The response's body: h2's receive stream as an HTTP body, each data
/// frame's bytes released back to the stream's window as it is read, the
/// trailers last. A request still being written when the response head
/// arrived (a peer that answers before it has read the whole request and
/// keeps reading) is written from here, as the body is read: no task for
/// that either.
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

    /// Always ready: whether the connection takes a stream is asked under
    /// the call, where a dead connection is re-dialled, because tonic's
    /// generated clients report a readiness error as an `Unknown` status
    /// without its source, which would lose the fault's nature.
    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: Request<tonic::body::Body>) -> Self::Future {
        let (mut parts, body) = request.into_parts();
        // The origin in front of the call's own path (what tonic's AddOrigin
        // layer wrote).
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
                    status.set_source(Arc::new(PolicyRefusal(reason)));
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
/// port. An `https://` or `grpcs://` endpoint is dialled under TLS by the
/// process's dial ([`set_tls_dial`]), and refused while none is set.
pub async fn connect_channel(
    endpoint: &str,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    connect_channel_with_timeout(endpoint, DEFAULT_CONNECT_TIMEOUT).await
}

/// Same as [`connect_channel`], but with an explicit connect timeout.
///
/// Callers that already bound the dial with their own deadline (health and
/// reachability probes) should pass that deadline through, so the socket of
/// a dial that runs past it is closed with the attempt rather than left to
/// the outer future being dropped.
pub async fn connect_channel_with_timeout(
    endpoint: &str,
    connect_timeout: Duration,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    connect_channel_with(endpoint, connect_timeout, &EngineDial::default()).await
}

/// Like [`connect_channel_with_timeout`], with one sensitive bearer header for every call.
/// An empty key clears it. An invalid key fails before dialing without exposing the key.
pub async fn connect_channel_with(
    endpoint: &str,
    connect_timeout: Duration,
    dial: &EngineDial,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    let channel = Channel::unconnected_with(endpoint, connect_timeout, dial)?;
    channel.shared.dial(false).await?;
    Ok(channel)
}

/// Same as [`connect_channel_with_timeout`], but an `https://` or
/// `grpcs://` endpoint is dialled by `tls` in place of the process's dial.
/// A plain endpoint is dialled in plain text all the same: the scheme says
/// which the worker speaks.
pub async fn connect_channel_with_tls(
    endpoint: &str,
    connect_timeout: Duration,
    tls: &Connector,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    let channel =
        Channel::unconnected_by(endpoint, connect_timeout, &EngineDial::default(), Some(tls))?;
    channel.shared.dial(false).await?;
    Ok(channel)
}

/// The protocol a gRPC handshake under TLS has to agree on: HTTP/2 names
/// itself over TLS, and a peer that agreed on nothing, or on another
/// protocol, would read the connection's first bytes as something else.
pub const ALPN_H2: &[u8] = b"h2";

/// The protocols a TLS dial of this channel offers: HTTP/2 alone. A
/// [`Connector`] for [`set_tls_dial`] or [`connect_channel_with_tls`] is
/// built with these, and a handshake that agrees on no `h2` fails the dial.
pub const TLS_ALPN: &[&[u8]] = &[ALPN_H2];

/// The process's dial for `https://` and `grpcs://` endpoints.
static TLS_DIAL: RwLock<Option<Connector>> = RwLock::new(None);

/// The process's dial, as it stands.
fn tls_dial() -> Option<Connector> {
    TLS_DIAL
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// The least time between the starts of two dials under this side's new
/// certificate, while the calls keep to the connection of before
/// ([`Shared::dial_beside_the_calls`]).
const RENEWAL_REDIAL: Duration = Duration::from_secs(5);

/// Whether the process dials under TLS alone ([`require_tls`]).
static TLS_ONLY: AtomicBool = AtomicBool::new(false);

/// How many times the process's dial or its requirement of TLS changed.
static TLS_DIAL_CHANGES: AtomicU64 = AtomicU64::new(0);

/// The count of the changes of the process's dial and of its requirement
/// of TLS, for a cache of channels that outlives a host: a channel keeps
/// the dial it was made with, so one made under an earlier count is made
/// again.
///
/// The count is read before the channels are made. Each change is counted
/// after it is in place, so channels made across a change carry the count
/// of before it and are made again.
pub(crate) fn tls_dial_changes() -> u64 {
    TLS_DIAL_CHANGES.load(Ordering::Acquire)
}

fn count_a_change_of_the_dial() {
    TLS_DIAL_CHANGES.fetch_add(1, Ordering::AcqRel);
}

/// Has every channel of this process made from here on dial under TLS: an
/// endpoint that is not `grpcs://` (`https://`) is refused where its
/// channel is made, before any dial. For a host that requires TLS to its
/// engines, as the last of its checks: the address of a plain engine that
/// came past every other is still not dialled. It stands until the host
/// takes its dial back ([`unset_tls_dial`]).
pub fn require_tls() {
    TLS_ONLY.store(true, Ordering::Release);
    count_a_change_of_the_dial();
}

/// Sets the dial of every `https://` and `grpcs://` endpoint of the process:
/// this side's certificate and the rules an engine's certificate passes by.
/// The files behind `tls` may change later, and each handshake reads them as
/// they are then; the dial itself is set once by the host that serves,
/// before the first worker is dialled, and taken back when that host ends
/// ([`unset_tls_dial`]).
///
/// The engine clients are made in many places and each dials by its
/// endpoint alone, so the dial is the process's rather than an argument of
/// every one of them.
///
/// # Errors
///
/// [`TlsDialAlreadySet`] when the process has a dial already. That dial
/// stays.
pub fn set_tls_dial(tls: Connector) -> Result<(), TlsDialAlreadySet> {
    let mut dial = TLS_DIAL.write().unwrap_or_else(PoisonError::into_inner);
    if dial.is_some() {
        return Err(TlsDialAlreadySet);
    }
    *dial = Some(tls);
    drop(dial);
    count_a_change_of_the_dial();
    Ok(())
}

/// Takes back the process's dial ([`set_tls_dial`]) and its requirement of
/// TLS ([`require_tls`]): for the host that set them, once it has ended, or
/// once its start failed after it set them. The process may then start a
/// host again, which sets its own. A channel made before keeps the dial it
/// was made with; the encoder's cached pools are made again at their next
/// use.
pub fn unset_tls_dial() {
    *TLS_DIAL.write().unwrap_or_else(PoisonError::into_inner) = None;
    TLS_ONLY.store(false, Ordering::Release);
    count_a_change_of_the_dial();
}

/// [`set_tls_dial`] was called a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlsDialAlreadySet;

impl fmt::Display for TlsDialAlreadySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the process's TLS dial is set already")
    }
}

impl std::error::Error for TlsDialAlreadySet {}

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

/// Whether `status` is this client's own for a call whose connection it
/// dropped at the keep-alive timeout ([`keep_alive_timeout_status`]): the
/// peer answered no ping, so the status is no answer of the worker's. Its
/// source says so; a worker's own `UNAVAILABLE` has none, whatever its
/// words.
pub fn is_keep_alive_timeout(status: &tonic::Status) -> bool {
    sources(status).any(|error| error.is::<KeepAliveTimeout>())
}

/// The status of a call whose connection this side dropped at the keep-alive
/// timeout: `UNAVAILABLE` "keep-alive timed out", the answer tonic gave that
/// case, over the timeout as its source (see [`is_keep_alive_timeout`]).
#[must_use]
pub fn keep_alive_timeout_status() -> tonic::Status {
    let mut status = tonic::Status::unavailable("keep-alive timed out");
    status.set_source(Arc::new(KeepAliveTimeout));
    status
}

#[derive(Debug)]
struct PolicyRefusal(&'static str);

impl fmt::Display for PolicyRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for PolicyRefusal {}

/// Only the local dial's policy can supply this source. An engine can send the same words.
pub fn policy_refusal(status: &tonic::Status) -> Option<&'static str> {
    sources(status).find_map(|error| error.downcast_ref::<PolicyRefusal>().map(|cause| cause.0))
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

/// The client gets a local dial or policy failure without the peer address kept for logs.
pub fn dial_failure_without_peer(status: &tonic::Status) -> Option<&str> {
    sources(status)
        .find_map(DialFailure::of)
        .map(DialFailure::without_peer)
        .or_else(|| policy_refusal(status))
}

/// Why this side refused the worker's certificate, when that is what
/// `status` says: the dial's TLS handshake ended in the refusal, or this
/// side closed the connection under the call because the rules changed and
/// its peer no longer passes them. `None` for every other status: an answer
/// of the worker, a dial that failed for another reason (a handshake the
/// worker ended is one: its reason is the worker's own).
pub fn peer_refusal(status: &tonic::Status) -> Option<Refusal> {
    sources(status).find_map(|error| {
        error
            .downcast_ref::<Refusal>()
            .copied()
            .or_else(|| DialFailure::of(error).and_then(DialFailure::refusal))
    })
}

/// [`peer_refusal`] for the error of a connect ([`connect_channel`] and the
/// clients' own): why this side refused the worker's certificate at the
/// connect's dial, when that is why it failed. A connect that fails leaves
/// no channel to ask ([`Channel::tls_refusal`]), so its error is what says
/// it. `None` for a connect that failed for any other reason.
pub fn connect_refusal(error: &(dyn std::error::Error + 'static)) -> Option<Refusal> {
    std::iter::successors(Some(error), |error| error.source())
        .find_map(|error| DialFailure::of(error).and_then(DialFailure::refusal))
}

/// The status of a call whose connection this side closed because its peer
/// no longer passes the rules: `UNAVAILABLE` with the reason in its words
/// and as its source (see [`peer_refusal`]).
#[must_use]
pub(crate) fn peer_refused_status(refusal: Refusal) -> tonic::Status {
    let mut status = tonic::Status::unavailable(refusal.to_string());
    status.set_source(Arc::new(refusal));
    status
}

/// The errors behind `status`, the nearest first.
fn sources(status: &tonic::Status) -> impl Iterator<Item = &(dyn std::error::Error + 'static)> {
    std::iter::successors(std::error::Error::source(status), |error| error.source())
}

/// Convert a `grpc://` or `grpcs://` endpoint to a tonic-compatible
/// `http://` or `https://` URI. Other schemes (or schemeless inputs) are
/// returned unchanged so callers can mix `http(s)://` and `grpc(s)://`
/// freely.
pub fn normalize_grpc_endpoint(endpoint: &str) -> String {
    match endpoint.split_once("://") {
        Some(("grpc", rest)) => format!("http://{rest}"),
        Some(("grpcs", rest)) => format!("https://{rest}"),
        _ => endpoint.to_string(),
    }
}

// --- the channel's own machinery --------------------------------------------

pub(crate) struct Shared {
    /// The origin: the scheme (`http`, or `https` under TLS) and authority
    /// of every call's URI.
    origin: Uri,
    /// The worker's API key as every call's `authorization` header, made
    /// once and marked sensitive (HPACK never indexes it, and its debug
    /// form holds no part of it); `None` for a worker that states no key.
    /// It replaces an `authorization` a call's own metadata carries: the
    /// worker's key is the channel's.
    authorization: Option<HeaderValue>,
    connect_timeout: Duration,
    /// The dial of an `https` origin; `None` for a plain one.
    tls: Option<Connector>,
    /// Why the latest dial's TLS handshake refused the peer; `None` once a
    /// handshake passed, and before any refused one.
    refused: Mutex<Option<Refusal>>,
    /// The models the channel's worker is registered for, once it said
    /// ([`Channel::bind_models`]): a peer whose certificate names a model
    /// passes a dial only when it names one of these.
    models: Mutex<Option<Arc<[String]>>>,
    /// The connection the clones share: the latest dial's, `None` before
    /// the first.
    live: Mutex<Option<Connection>>,
    /// Held for the length of a dial, so a dead connection is re-dialled
    /// once however many callers find it dead; the guard carries the
    /// failure the last dial ended in (`None` after a connection), for the
    /// callers that queued behind that dial.
    dial: tokio::sync::Mutex<Option<DialFailure>>,
    /// Dials finished so far: a caller reads it before queuing for the
    /// lock and knows, once it holds the lock, whether a dial ended while
    /// it waited.
    dials: AtomicU64,
    /// The dial under this side's new certificate that runs beside the
    /// calls, while they keep to the connection of before
    /// ([`Shared::dial_beside_the_calls`]).
    renewal_dial: Mutex<RenewalDial>,
}

/// The dial under this side's new certificate, as the calls that start it
/// find it.
#[derive(Default)]
struct RenewalDial {
    /// When the last one started.
    started: Option<Instant>,
    /// Whether it still runs.
    runs: bool,
}

/// Says the dial under this side's new certificate is over, when its task
/// ends, however it ends. A task that panics, or is dropped with its
/// runtime, marks the dial as over too, so a later call starts another.
struct RenewalDialOver(Arc<Shared>);

impl Drop for RenewalDialOver {
    fn drop(&mut self) {
        self.0
            .renewal_dial
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .runs = false;
    }
}

impl Channel {
    /// A channel to `endpoint` that dials on its first call, a TLS endpoint
    /// by the process's dial.
    #[cfg(test)]
    pub(crate) fn unconnected(endpoint: &str, connect_timeout: Duration) -> Result<Self, BoxError> {
        Self::unconnected_with(endpoint, connect_timeout, &EngineDial::default())
    }

    /// A channel to `endpoint` that dials on its first call, every call
    /// carrying the API key of `dial`, a TLS endpoint by the process's
    /// dial.
    pub(crate) fn unconnected_with(
        endpoint: &str,
        connect_timeout: Duration,
        dial: &EngineDial,
    ) -> Result<Self, BoxError> {
        Self::unconnected_by(endpoint, connect_timeout, dial, tls_dial().as_ref())
    }

    /// [`Self::unconnected_with`], a TLS endpoint by `tls`. A TLS endpoint
    /// without a dial is refused here, before any dial, in words that say
    /// what is missing.
    pub(crate) fn unconnected_by(
        endpoint: &str,
        connect_timeout: Duration,
        dial: &EngineDial,
        tls: Option<&Connector>,
    ) -> Result<Self, BoxError> {
        let key = checked_key(dial)?.map(Arc::as_ref);
        let shared = Shared::unconnected_by(endpoint, connect_timeout, key, tls)?;
        Ok(Self::from_shared(shared, dial))
    }

    pub(crate) fn from_shared(shared: Arc<Shared>, dial: &EngineDial) -> Self {
        Self {
            shared,
            policy: dial.policy_guard().cloned(),
        }
    }

    /// The peer as the diagnostics name it: host and port.
    pub(crate) fn peer(&self) -> String {
        peer_of(&self.shared.origin)
    }

    /// The worker as its certificate names it, on the connection in use:
    /// its serial, its URI name, and the model that name holds where the
    /// dial's rules read one. `None` for a plain endpoint, and while the
    /// channel holds no connection (before its first dial).
    pub fn tls_peer(&self) -> Option<Arc<Peer>> {
        self.shared
            .live()
            .and_then(|connection| connection.end.peer.clone())
    }

    /// Why this side refuses the worker by its certificate, as things
    /// stand: the reason the rules' last reload refused the peer of the
    /// channel's connection for, or the reason the latest dial ended with
    /// (its handshake, or the model its certificate names). `None` for a
    /// worker that passes, for a plain endpoint, and before the first dial.
    ///
    /// The answer follows a reload of the rules at once: the reload writes
    /// it before it returns, and from then on no call starts on the
    /// refused connection. A refused worker stays refused until a dial of
    /// the channel passes again, and a dial runs under a call: the caller
    /// that keeps a refused worker out of its choice still probes it.
    ///
    /// A connection closed because the certificate it was opened with ran
    /// out of date is no refusal of the worker: a worker that renews in
    /// time holds another certificate by then. The next dial judges that
    /// one, and a worker that still shows a certificate out of date is
    /// refused there, with [`Refusal::NotInDate`] as the answer here.
    pub fn tls_refusal(&self) -> Option<Refusal> {
        // A plain channel has no peer to refuse: no lock for it.
        self.shared.tls.as_ref()?;
        let closed_for = self
            .shared
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(Connection::refused)
            .filter(|refusal| *refusal != Refusal::NotInDate);
        closed_for.or_else(|| {
            *self
                .shared
                .refused
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        })
    }
}

impl Channel {
    /// Binds the channel to the models its worker is registered for, each
    /// by every name it goes by. Where the dial's rules read a model from
    /// the peer's certificate ([`Peer::model`]), the peer passes a dial of
    /// this channel only when it names one of `models`: an engine of
    /// another model that comes to stand at the worker's address, with a
    /// certificate that passes every other rule, is refused as one with a
    /// wrong name ([`Refusal::WrongName`]), at the dial, before any call.
    /// A certificate that names no model passes as before. A worker
    /// registered for no model has none for a certificate to name: its
    /// channel, bound to an empty list, refuses every peer that names one.
    ///
    /// The connection the channel holds is judged here too: one to a peer
    /// of another model is let go, and [`Self::tls_refusal`] says why.
    pub fn bind_models<M: Into<String>>(&self, models: impl IntoIterator<Item = M>) {
        let models: Arc<[String]> = models.into_iter().map(Into::into).collect();
        *self
            .shared
            .models
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(models);
        let mut live = self
            .shared
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(connection) = live.as_ref() else {
            return;
        };
        if self.shared.other_model(connection).is_some() {
            *live = None;
            *self
                .shared
                .refused
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(Refusal::WrongName);
        }
    }

    /// The models the channel is bound to ([`Self::bind_models`]); `None`
    /// until its worker said them.
    pub fn bound_models(&self) -> Option<Arc<[String]>> {
        self.shared
            .models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// `endpoint` as the origin of a channel's calls: an `http://` or `https://`
/// URI with a host, the gRPC scheme normalised first, its authority the host
/// and port alone.
///
/// A userinfo written into a worker URL (`user:secret@host:port`) stays out
/// of the origin: `http` keeps it in the URI's authority and h2 writes that
/// authority whole into every request's `:authority`, a pseudo-header that
/// names the host and port and nothing else, so it is cut here, once, as the
/// origin is built. The host and port stay as the endpoint wrote them (an
/// IPv6 literal's brackets, a port left to the default).
///
/// Any other scheme, or none, is refused. Whether an `https://` origin has
/// a TLS dial is the channel's question (`Channel::unconnected_with`).
fn origin_of(endpoint: &str) -> Result<Uri, BoxError> {
    let origin: Uri = normalize_grpc_endpoint(endpoint).parse()?;
    if !matches!(origin.scheme_str(), Some("http" | "https")) {
        return Err(format!(
            "{}: only http (grpc) and https (grpcs) endpoints are supported",
            peer_of(&origin)
        )
        .into());
    }
    // The authority as the calls write it: what follows the userinfo, when
    // the endpoint carries one.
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

/// `key` as an `authorization` header value, `Bearer KEY`, as an HTTP
/// worker's key goes on every request to it, marked sensitive. The error
/// names no part of the key.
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
    format!("{}:{}", origin.host().unwrap_or_default(), port_of(origin))
}

/// The port `origin` is dialled at: its own, else its scheme's.
fn port_of(origin: &Uri) -> u16 {
    let of_scheme = if origin.scheme_str() == Some("https") {
        443
    } else {
        80
    };
    origin.port_u16().unwrap_or(of_scheme)
}

impl Shared {
    /// What a channel to `endpoint` shares, before its first dial: every
    /// call carries `key`, and a TLS endpoint is dialled by the process's
    /// dial.
    pub(crate) fn unconnected(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
    ) -> Result<Arc<Self>, BoxError> {
        Self::unconnected_by(endpoint, connect_timeout, key, tls_dial().as_ref())
    }

    /// [`Self::unconnected`], a TLS endpoint by `tls`. The key is read
    /// first: one that no header carries fails before the endpoint is
    /// looked at, in words that hold no part of it.
    fn unconnected_by(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
        tls: Option<&Connector>,
    ) -> Result<Arc<Self>, BoxError> {
        let authorization = key.map(bearer).transpose()?;
        let origin = origin_of(endpoint)?;
        if origin.scheme_str() != Some("https") && TLS_ONLY.load(Ordering::Acquire) {
            return Err(format!(
                "{}: the process dials its engines under TLS alone, and the endpoint is not \
                 grpcs:// (https://)",
                peer_of(&origin)
            )
            .into());
        }
        let tls = if origin.scheme_str() == Some("https") {
            let Some(tls) = tls else {
                return Err(format!(
                    "{}: a grpcs (https) endpoint is dialled under TLS and no TLS dial is set: \
                     it needs a client certificate, its key and the trust roots",
                    peer_of(&origin)
                )
                .into());
            };
            Some(tls.clone())
        } else {
            None
        };
        Ok(Arc::new(Self {
            origin,
            authorization,
            connect_timeout,
            tls,
            refused: Mutex::new(None),
            models: Mutex::new(None),
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(None),
            dials: AtomicU64::new(0),
            renewal_dial: Mutex::default(),
        }))
    }

    /// The connection the clones share, if there is one.
    fn live(&self) -> Option<Connection> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The connection the clones share, unless this side refuses its peer
    /// or the connection is retired ([`Connection::retired`]): a call takes
    /// no such connection, and dials, which asks the rules in use. The
    /// calls a retired connection has go on to their end on it.
    ///
    /// One retired connection is taken all the same, and the answer says
    /// so with `true`: the one this side's own new certificate retired and
    /// nothing else did. The engine serves it until the certificate it was
    /// opened with runs out of date, and the calls keep to it until a dial
    /// under the new certificate passes ([`Self::dial_beside_the_calls`]).
    fn usable(&self) -> Option<(Connection, bool)> {
        let live = self.live()?;
        if !live.retired() {
            return Some((live, false));
        }
        live.retired_for_renewal_alone().then_some((live, true))
    }

    /// The live connection, where this side's own new certificate retired
    /// it and nothing else did, the certificate it was opened with is in
    /// date still, and it is not gone: the connection the calls keep to
    /// while a dial under the new certificate runs.
    fn connection_before_renewal(&self) -> Option<Connection> {
        let mut before = self.live().filter(Connection::retired_for_renewal_alone)?;
        let mut probe = Context::from_waker(Waker::noop());
        (!matches!(before.requests.poll_ready(&mut probe), Poll::Ready(Err(_)))).then_some(before)
    }

    /// The model the peer of `connection` names in its certificate, when
    /// the channel is bound to models and that is none of them
    /// ([`Channel::bind_models`]).
    fn other_model<'a>(&self, connection: &'a Connection) -> Option<&'a str> {
        let named = connection.end.peer.as_ref()?.model.as_deref()?;
        let bound = self
            .models
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()?;
        (!bound.iter().any(|model| model == named)).then_some(named)
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one a dial under the
    /// call gives.
    async fn ready(self: &Arc<Self>) -> Result<Connection, BoxError> {
        if let Some((mut live, before_renewal)) = self.usable() {
            if before_renewal {
                self.dial_beside_the_calls();
            }
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
                return Ok(live);
            }
        }
        // Boxed: the dial is by far the largest thing a call may await,
        // and a call comes here only when it found no connection. Held
        // inline, its size would be allocated for every request.
        let mut connection = Box::pin(self.connected()).await?;
        poll_fn(|cx| connection.requests.poll_ready(cx))
            .await
            .map_err(|e| connection.end.failure(e))?;
        Ok(connection)
    }

    /// A connection for a call that found none alive: the one another caller
    /// dialled meanwhile, else this caller's own dial, under the dial lock so
    /// a dead engine is dialled once however many callers queue. A dial that
    /// fails is the call's `UNAVAILABLE`, as tonic reads its connect errors.
    async fn connected(&self) -> Result<Connection, BoxError> {
        let dials_before = self.dials.load(Ordering::Acquire);
        let mut last_dial = self.dial.lock().await;
        if let Some((mut live, _)) = self.usable() {
            // Alive unless h2 says the connection is gone: a connection at
            // the peer's concurrency limit is alive and queues the call.
            let mut probe = Context::from_waker(Waker::noop());
            if !matches!(live.requests.poll_ready(&mut probe), Poll::Ready(Err(_))) {
                return Ok(live);
            }
        }
        // A dial that ended in a failure while this caller waited for the
        // lock is this caller's answer too: the callers behind a dial that
        // times out pay one connect timeout between them, not one each.
        let dialled_meanwhile = self.dials.load(Ordering::Acquire) != dials_before;
        if let (true, Some(failure)) = (dialled_meanwhile, last_dial.as_ref()) {
            return Err(ConnectError(std::io::Error::other(failure.clone()).into()).into());
        }
        let dialled = self.dial(false).await;
        *last_dial = dialled
            .as_ref()
            .err()
            .map(|error| DialFailure::replay_of(error.as_ref()));
        self.dials.fetch_add(1, Ordering::Release);
        Ok(dialled.map_err(ConnectError)?)
    }

    /// Starts the dial under this side's new certificate, in a task of its
    /// own, for a call that took the connection of before. No dial starts
    /// while one runs, nor less than [`RENEWAL_REDIAL`] after the start of
    /// the one before.
    ///
    /// This side took a new certificate, which retired the live connection.
    /// The engine may not admit the new one yet: its allow list is a step
    /// behind, say. It still serves the connection of before, until the
    /// certificate that was opened with runs out. So the calls keep to that
    /// connection, and wait for no dial: one that hangs, on an engine whose
    /// new connections get no answer, costs them nothing. The dial is no
    /// call's, so no call that ends takes it along.
    #[expect(
        clippy::disallowed_methods,
        reason = "a dial leaves nothing to finish: the process may end with one in flight"
    )]
    fn dial_beside_the_calls(self: &Arc<Self>) {
        {
            let mut dial = self
                .renewal_dial
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let paused = dial
                .started
                .is_some_and(|started| started.elapsed() < RENEWAL_REDIAL);
            if dial.runs || paused {
                return;
            }
            *dial = RenewalDial {
                started: Some(Instant::now()),
                runs: true,
            };
        }
        let over = RenewalDialOver(Arc::clone(self));
        tokio::spawn(async move {
            over.0.dial_under_the_new_certificate().await;
        });
    }

    /// One dial under this side's new certificate, under the dial lock,
    /// while the connection of before serves the calls.
    ///
    /// The dial waits for the engine's answer to a ping: an engine that
    /// does not admit the new certificate ends the connection at its own
    /// handshake, after this side's is over. A dial that passes publishes
    /// its connection, and the calls move to it. One that fails leaves the
    /// calls where they are, and is tried again later.
    ///
    /// One failure moves them: this side's refusal of the engine, by the
    /// certificate the engine shows now. The connection of before is then
    /// to an engine this side would not dial, and no call takes it from
    /// here on: each dials, and reads the refusal.
    async fn dial_under_the_new_certificate(&self) {
        let mut last_dial = self.dial.lock().await;
        // As it stands under the lock: a dial that ran meanwhile may have
        // published another connection, and this one may be gone.
        let Some(before) = self.connection_before_renewal() else {
            return;
        };
        let dialled = self.dial(true).await;
        if let Err(error) = &dialled {
            let refused = DialFailure::of(error.as_ref()).and_then(DialFailure::refusal);
            if refused.is_some() {
                let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
                if live
                    .as_ref()
                    .is_some_and(|live| Arc::ptr_eq(&live.end, &before.end))
                {
                    *live = None;
                }
            } else {
                warn!(
                    "the dial of {} under this side's new certificate failed: {error}. The \
                     connection opened under the certificate before it serves on. A later \
                     call starts the dial again, {RENEWAL_REDIAL:?} or more after the start \
                     of this one",
                    peer_of(&self.origin)
                );
            }
        }
        *last_dial = dialled
            .as_ref()
            .err()
            .map(|error| DialFailure::replay_of(error.as_ref()));
        self.dials.fetch_add(1, Ordering::Release);
    }

    /// Dials the origin and publishes the connection to the clones. Under
    /// TLS it also keeps whether this side refused the peer, at the
    /// handshake or for the model its certificate names: a dial that
    /// failed for another reason says nothing of the peer's certificate,
    /// and leaves what the dial before it found.
    ///
    /// With `answered`, the dial passes only once the peer answered a ping
    /// on the new connection ([`connection::connect`]): for the dial that
    /// runs while the connection of before serves the calls.
    async fn dial(&self, answered: bool) -> Result<Connection, BoxError> {
        let connected = connection::connect(
            &self.origin,
            self.connect_timeout,
            self.tls.as_ref(),
            answered,
        )
        .await;
        // The check of the peer's model and the publication are one step
        // under the lock of the live connection. Models that are bound
        // meanwhile ([`Channel::bind_models`]) are then seen by the check,
        // or find the connection published and judge it there.
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        let dialled = connected.and_then(|connection| match self.other_model(&connection) {
            None => Ok(connection),
            Some(model) => Err(DialFailure::other_model(&peer_of(&self.origin), model).into()),
        });
        // Only a TLS dial refuses a peer, so a plain one leaves `None` here.
        match &dialled {
            Ok(_) => *self.refused.lock().unwrap_or_else(PoisonError::into_inner) = None,
            Err(error) => {
                if let Some(refusal) =
                    DialFailure::of(error.as_ref()).and_then(DialFailure::refusal)
                {
                    *self.refused.lock().unwrap_or_else(PoisonError::into_inner) = Some(refusal);
                }
            }
        }
        let connection = dialled?;
        let previous = live.replace(connection.clone());
        drop(live);
        if previous.is_some() {
            info!(
                "re-dialled {} after its connection ended or was retired",
                peer_of(&self.origin)
            );
        }
        Ok(connection)
    }
}

/// The call once its stream is open: the request body written, the response
/// head awaited, the response body handed over as it arrives. The write and
/// the head are polled together, so a peer that answers before it has read
/// the whole request is heard: an answer that ends the stream, or carries
/// the gRPC status, is the call's whole answer and the rest of the body
/// stays unwritten; any other early head hands the write to the response
/// body, which finishes it as it is read.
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

/// How a request body's write ended short of the stream's end.
enum Unwritten {
    /// The body itself failed (its encoder refused a message): the stream is
    /// reset and the body's error is the call's.
    Body(BoxError),
    /// The stream ended under the write (the peer reset it, the connection
    /// went away): the response says how.
    Stream,
}

fn stream_ended(error: impl fmt::Display) -> Unwritten {
    debug!("the request body was not written in full: {error}");
    Unwritten::Stream
}

/// How much of the body's first data goes to h2 with no wait for send
/// capacity: one DATA frame of the protocol's default size. h2 grants a
/// stream no capacity before it has written the stream's HEADERS, so a
/// wait there lets the connection write the HEADERS alone and the data in
/// a second write; data handed over first goes out with the HEADERS in one
/// write, still under the stream's window.
const FIRST_DATA: usize = 16 * 1024;

/// The request body's write to its stream, under the stream's send window:
/// one DATA frame per message, the one the body ends with flagged as the
/// stream's end (so a one-message body is one frame), the trailers last when
/// the body has them. A future the call polls with the response head, and
/// the response body after it when the head came first; it holds no
/// reference, so it moves between the two. Past its first [`FIRST_DATA`]
/// bytes, the body waits for capacity.
#[derive(Debug)]
struct BodyWrite {
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    /// The frame read ahead of the one being written, to learn whether that
    /// one is the body's last (`Some(None)`: it is).
    next: Option<Option<Result<Frame<Bytes>, tonic::Status>>>,
    /// The data waiting for the window, and whether it ends the stream.
    pending: Option<(Bytes, bool)>,
    /// Whether the body's first data went to h2 (with no wait).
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

    /// The next frame of the body, read ahead or awaited.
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
                            // The send side closed under the write: the peer
                            // reset the stream, or the connection failed. The
                            // response says how.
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
                // The body ended without a frame flagged as its last: an
                // empty frame ends the stream.
                None => this.pending = Some((Bytes::new(), true)),
                // The body failed, not the stream: nothing of the peer's
                // will end it, so the call does, and its error is the
                // body's.
                Some(Err(e)) => {
                    this.stream.send_reset(Reason::CANCEL);
                    return Poll::Ready(Err(Unwritten::Body(e.into())));
                }
                Some(Ok(frame)) => match frame.into_data() {
                    Ok(data) => {
                        // A look at what follows, without waiting for it: a
                        // body that is already at its end makes this frame
                        // the stream's last.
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

/// For the tests that need a dial to fail.
#[cfg(test)]
pub(crate) mod testing {
    use std::net::{Ipv4Addr, SocketAddr};

    use tokio::net::TcpSocket;

    /// A loopback endpoint whose dial is refused at once on any host: the
    /// port is bound, so nothing else can take it while this value lives, and
    /// not listening, so the host's own stack answers the connect with a
    /// reset. No name is resolved and nothing leaves the host. (A made-up
    /// scheme such as `invalid://endpoint` is no such endpoint: it is dialled
    /// as plain HTTP/2 at port 80 of the host `endpoint`, and the connect
    /// succeeds wherever that name resolves to a listener.)
    pub(crate) struct RefusedEndpoint {
        _reservation: TcpSocket,
        pub(crate) url: String,
    }

    pub(crate) fn refused_endpoint() -> RefusedEndpoint {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let port = socket.local_addr().expect("the bound port").port();
        RefusedEndpoint {
            _reservation: socket,
            url: format!("grpc://127.0.0.1:{port}"),
        }
    }

    /// A loopback endpoint whose dials black-hole: a listener whose accept
    /// queue is full drops the SYNs that follow (Linux), so a connect runs
    /// into its timeout. The queued connections live as long as this value
    /// and nothing leaves the host. Linux only, as its one test is.
    #[cfg(target_os = "linux")]
    pub(crate) struct BlackHoleEndpoint {
        _listener: tokio::net::TcpListener,
        _queued: Vec<tokio::net::TcpStream>,
        pub(crate) url: String,
    }

    #[cfg(target_os = "linux")]
    pub(crate) async fn black_hole_endpoint() -> BlackHoleEndpoint {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let address = socket.local_addr().expect("the bound address");
        let listener = socket.listen(1).expect("a listener");
        let mut queued = Vec::new();
        // The queue is full once a connect no longer completes.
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
