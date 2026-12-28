//! The engine clients' HTTP/2 channel: one connection per engine, every call
//! run over h2 from the task that makes it.
//!
//! Each gRPC client of this crate (`vllm_engine`, `sglang_scheduler`,
//! `tokenspeed_scheduler`, `trtllm_service`, `mlx_engine`, and the EPD
//! encode client `tokenspeed_encoder`) connects to its backend the same
//! way: accept `http://`/`grpc://` (or TLS `https://`/`grpcs://`), convert the
//! gRPC scheme to its HTTP equivalent, dial under a connect timeout, and
//! run every call over a [`Channel`] with the same keep-alive and window
//! profile. This module centralises that pipeline so adding a new engine,
//! or tuning the transport profile, touches one place instead of one per
//! client.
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

#[cfg(feature = "test-util")]
use std::io::{Error as IoError, ErrorKind, Result as IoResult};
use std::{
    any::Any,
    fmt,
    future::{poll_fn, Future},
    net::SocketAddr,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    pin::{pin, Pin},
    sync::{
        atomic::{fence, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, PoisonError, Weak,
    },
    task::{ready, Context, Poll, Waker},
    thread::ThreadId,
    time::Duration,
};

use h2::{client, Reason, RecvStream, SendStream};
use http_body::Frame;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use rustls::{
    crypto::{ring, CryptoProvider},
    pki_types::{pem::PemObject, CertificateDer, DnsName, PrivateKeyDer, ServerName},
    server::ParsedCertificate,
    version::{TLS12, TLS13},
    ClientConfig, RootCertStore,
};
use smg_worker::worker::{
    EngineDial, GrpcPolicyRefusal, GrpcSendPolicy, TransportState, TransportStateHook,
};
#[cfg(feature = "test-util")]
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::oneshot;
use tokio_rustls::TlsConnector;
use tonic::{
    codegen::{
        http::{
            header::{HeaderName, HeaderValue, AUTHORIZATION, USER_AGENT},
            uri::{Authority, Uri},
            HeaderMap, Request, Response, StatusCode, Version,
        },
        Body as _, Bytes, Service,
    },
    Code, ConnectError,
};
use tracing::{debug, info};

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout, TlsDial, ALPN_H2};
use crate::RequestDeadline;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

static GRPC_STATUS: HeaderName = HeaderName::from_static("grpc-status");

/// The response metadata key under which a servicer's health check names its instance.
pub const INSTANCE_ID_METADATA_KEY: &str = "smg-instance-id";

const MAX_PROBE_BODY_BYTES: usize = 64 * 1024;

fn check_policy(policy: Option<&dyn GrpcSendPolicy>) -> Result<(), tonic::Status> {
    if let Some(policy) = policy {
        policy.check().map_err(|reason| {
            let mut status = tonic::Status::unavailable(reason);
            status.set_source(Arc::new(GrpcPolicyRefusal(reason)));
            status
        })?;
    }
    Ok(())
}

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

#[derive(Debug)]
struct AbortOnDrop(tokio::task::AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Debug)]
enum WriteDriver {
    Inline(BodyWrite),
    Detached {
        _guard: AbortOnDrop,
        error: oneshot::Receiver<BoxError>,
    },
}

/// The confirmation epoch a call was sent in: its success confirms the connection in that epoch only.
#[derive(Debug)]
struct ConfirmToken {
    shared: Weak<Shared>,
    epoch: u64,
}

/// The response's body: h2's receive stream as an HTTP body, each data frame's bytes released back
/// to the stream's window as it is read, the trailers last.
#[derive(Debug)]
pub struct RecvBody {
    stream: RecvStream,
    write: Option<WriteDriver>,
    end: Arc<End>,
    confirm: Option<ConfirmToken>,
    framing: GrpcFraming,
}

#[derive(Debug, Default)]
struct GrpcFraming {
    header: [u8; 5],
    header_len: u8,
    remaining: usize,
    complete: bool,
    invalid: bool,
    allow_compressed: bool,
}

impl GrpcFraming {
    fn feed(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() && !self.invalid {
            if self.remaining > 0 {
                let take = self.remaining.min(bytes.len());
                self.remaining -= take;
                bytes = &bytes[take..];
                self.complete |= self.remaining == 0;
            } else {
                let start = usize::from(self.header_len);
                let take = (5 - start).min(bytes.len());
                self.header[start..start + take].copy_from_slice(&bytes[..take]);
                self.header_len += take as u8;
                bytes = &bytes[take..];
                if self.header_len == 5 {
                    self.header_len = 0;
                    let [flag, b0, b1, b2, b3] = self.header;
                    self.invalid = flag > u8::from(self.allow_compressed);
                    self.remaining = u32::from_be_bytes([b0, b1, b2, b3]) as usize;
                    self.complete |= !self.invalid && self.remaining == 0;
                }
            }
        }
    }

    fn is_complete(&self) -> bool {
        !self.invalid && self.complete && self.header_len == 0 && self.remaining == 0
    }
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
        let path = parts.uri.path();
        let detach_write = path == crate::realtime::SESSION_PATH;
        let confirm = (self.shared.transport_hook.is_some()
            && !path.ends_with("/SubscribeKvEvents")
            && !path.ends_with("/HealthCheck")
            && !path.starts_with("/grpc.health.v1.Health/")
            && !path.ends_with("/GetLoads")
            && !path.ends_with("/Generate")
            && !detach_write)
            .then(|| Arc::downgrade(&self.shared));
        let request = Request::from_parts(parts, ());
        let ended = body.is_end_stream();
        let shared = Arc::clone(&self.shared);
        let policy = self.policy.clone();
        Box::pin(async move {
            let mut connection = if let Some(pinned) = &shared.pinned {
                let mut connection = pinned.clone();
                poll_fn(|cx| connection.requests.poll_ready(cx))
                    .await
                    .map_err(|e| connection.end.failure(e))?;
                connection
            } else {
                shared.ready().await?
            };
            // A queued call or a retained client's Abort can outlive plaintext permission.
            check_policy(policy.as_deref())?;
            let confirm = confirm.and_then(|shared| {
                let epoch = connection.end.unconfirmed_epoch()?;
                Some(ConfirmToken { shared, epoch })
            });
            let (response, stream) = connection
                .requests
                .send_request(request, ended)
                .map_err(|e| connection.end.failure(e))?;
            exchange(
                response,
                stream,
                body,
                connection.end,
                confirm,
                ended,
                detach_write,
            )
            .await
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
/// port. TLS endpoints are refused here; use [`connect_channel_with_tls`]
/// for `grpcs://` or `https://` endpoints.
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

/// TLS and optional mTLS settings for `grpcs://` (`https://`) channels.
#[derive(Clone)]
pub struct GrpcTlsConfig {
    connector: TlsConnector,
    sni_override: Option<ServerName<'static>>,
}

impl fmt::Debug for GrpcTlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GrpcTlsConfig")
    }
}

impl GrpcTlsConfig {
    /// Build from CA PEM bundles and an optional combined client certificate + private key PEM.
    pub fn from_pem(ca_pems: &[Vec<u8>], client_identity: Option<&[u8]>) -> Result<Self, BoxError> {
        let mut roots = RootCertStore::empty();
        for (i, pem) in ca_pems.iter().enumerate() {
            validate_pem_framing(pem).map_err(|r| format!("CA bundle #{i}: {r}"))?;
            let mut certs = CertificateDer::pem_slice_iter(pem).peekable();
            if certs.peek().is_none() {
                return Err(format!("CA bundle #{i} has no certificates").into());
            }
            for cert in certs {
                roots.add(cert.map_err(|_| format!("malformed CA cert #{i}"))?)?;
            }
        }
        if roots.is_empty() {
            return Err("TLS config has no trusted CA certificates".into());
        }
        let provider = CryptoProvider::get_default()
            .cloned()
            .unwrap_or_else(|| Arc::new(ring::default_provider()));
        let builder = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&TLS13, &TLS12])?
            .with_root_certificates(roots);
        let Some(pem) = client_identity else {
            return Ok(Self::from_client_config(builder.with_no_client_auth()));
        };
        // Never echo PEM parser errors: they can quote private-key bytes.
        validate_pem_framing(pem).map_err(|_| "malformed client identity PEM")?;
        let certs: Vec<_> = CertificateDer::pem_slice_iter(pem)
            .collect::<Result<_, _>>()
            .map_err(|_| "malformed client certificate PEM")?;
        let mut keys = PrivateKeyDer::pem_slice_iter(pem);
        let key = keys
            .next()
            .transpose()
            .map_err(|_| "malformed client key PEM")?;
        let Some(key) = key.filter(|_| !certs.is_empty() && keys.next().is_none()) else {
            return Err("client identity must hold cert(s) and one private key".into());
        };
        ParsedCertificate::try_from(&certs[0])
            .map_err(|e| format!("client leaf certificate: {e}"))?;
        // DER check only, the store is dropped: `RootCertStore::add` parses with webpki's
        // trust-anchor rules, which skip CA-only critical extensions `ParsedCertificate` refuses.
        let mut chain = RootCertStore::empty();
        for (i, cert) in certs.iter().enumerate().skip(1) {
            chain
                .add(CertificateDer::from(cert.as_ref()))
                .map_err(|_| format!("malformed client intermediate cert #{i}"))?;
        }
        Ok(Self::from_client_config(
            builder.with_client_auth_cert(certs, key)?,
        ))
    }

    /// Wrap a prebuilt `rustls::ClientConfig`, enforcing HTTP/2 ALPN (`h2`) and SNI (RFC 9113 §9.2).
    pub fn from_client_config(mut config: ClientConfig) -> Self {
        config.enable_sni = true;
        config.alpn_protocols = vec![ALPN_H2.to_vec()];
        Self {
            connector: TlsConnector::from(Arc::new(config)),
            sni_override: None,
        }
    }

    /// Override wire SNI and certificate hostname verification for IP-addressed engines.
    pub fn with_sni_hostname(mut self, hostname: &str) -> Result<Self, BoxError> {
        let dns = DnsName::try_from(hostname.to_owned())
            .map_err(|_| format!("invalid TLS SNI hostname {hostname:?}"))?;
        self.sni_override = Some(ServerName::DnsName(dns));
        Ok(self)
    }
}

fn validate_pem_framing(pem: &[u8]) -> Result<(), &'static str> {
    let text = std::str::from_utf8(pem).map_err(|_| "non-UTF-8 PEM")?;
    let mut open = None;
    for line in text.split(['\r', '\n']).map(str::trim_end) {
        let t = line.trim_start();
        if t.len() != line.len() && (t.starts_with("-----BEGIN ") || t.starts_with("-----END ")) {
            return Err("indented PEM boundary");
        }
        if let Some(rest) = line.strip_prefix("-----BEGIN ") {
            let label = rest.strip_suffix("-----").ok_or("malformed PEM BEGIN")?;
            if label.is_empty() || open.replace(label).is_some() {
                return Err("unclosed or nested PEM BEGIN");
            }
        } else if let Some(rest) = line.strip_prefix("-----END ") {
            let label = rest.strip_suffix("-----").ok_or("malformed PEM END")?;
            if open.take() != Some(label) {
                return Err("mismatched PEM END");
            }
        }
    }
    open.map_or(Ok(()), |_| Err("unclosed PEM block"))
}

/// An empty key clears the header; an invalid key fails before dialing without exposing the key.
pub async fn connect_channel_with(
    endpoint: &str,
    connect_timeout: Duration,
    dial: &EngineDial,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    connect_channel_with_tls(endpoint, connect_timeout, dial, None).await
}

/// Connect a [`Channel`] with optional TLS/mTLS configuration for `grpcs://` (`https://`) endpoints.
pub async fn connect_channel_with_tls(
    endpoint: &str,
    connect_timeout: Duration,
    dial: &EngineDial,
    tls: Option<GrpcTlsConfig>,
) -> Result<Channel, Box<dyn std::error::Error + Send + Sync>> {
    let channel = Channel::unconnected_with_tls(endpoint, connect_timeout, dial, tls)?;
    channel.shared.dial().await?;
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

#[cfg(feature = "test-util")]
type CustomDial = Arc<
    dyn Fn(
            RequestDeadline,
            Option<Weak<Shared>>,
        ) -> Pin<Box<dyn Future<Output = Result<Connection, BoxError>> + Send>>
        + Send
        + Sync,
>;

enum TransportNotice<'a> {
    ConnectionFailed(&'a Arc<End>),
    ConnectionConfirmed { end: &'a Arc<End>, epoch: u64 },
    DialFailed,
}

/// A reply that confirmed `end`, in the confirmed `epoch` it opened.
struct Confirmation {
    thread: ThreadId,
    end: Arc<End>,
    epoch: u64,
}

/// What the hook has not been given yet: the latest failure and a confirmation that followed it.
/// The thread that stored either one delivers it.
#[derive(Default)]
struct HookSlot {
    /// The thread that stored the failure; a newer failure replaces both notices.
    failed: Option<ThreadId>,
    /// Settles `failed` if it is delivered first.
    confirmed: Option<Confirmation>,
    /// The thread that is running the hook.
    running: Option<ThreadId>,
}

/// Drops a hook's panic payload. The drop can panic too, so it gives up after four attempts.
fn release_panic_payload(payload: Box<dyn Any + Send>) {
    let mut next = Some(payload);
    for _ in 0..4 {
        let Some(payload) = next.take() else { return };
        next = catch_unwind(AssertUnwindSafe(|| drop(payload))).err();
    }
    std::mem::forget(next);
}

fn lock_ignoring_poison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Default pooled HTTP/2 connection count per encode endpoint.
pub(crate) const ENCODE_CONNS_PER_ENDPOINT: usize = 4;

struct SiblingPool {
    peer: SocketAddr,
    slots: Box<[Arc<Shared>]>,
    next: AtomicUsize,
}

pub(crate) struct Shared {
    /// The `http://` or `https://` origin: the scheme and authority of every call's URI.
    origin: Uri,
    /// The worker's API key as every call's `authorization` header, made
    /// once and marked sensitive (HPACK never indexes it, and its debug
    /// form holds no part of it); `None` for a worker that states no key.
    /// It replaces an `authorization` a call's own metadata carries: the
    /// worker's key is the channel's.
    authorization: Option<HeaderValue>,
    connect_timeout: Duration,
    tls: Option<TlsDial>,
    /// The connection the clones share: the latest dial's, `None` before
    /// the first.
    live: Mutex<Option<Connection>>,
    /// Held for the length of a dial; the guard carries the failure the last dial ended in (`None`
    /// after a connection), for callers queued behind it.
    dial: tokio::sync::Mutex<Option<DialFailure>>,
    /// Dials finished so far: a caller reads it before queuing for the
    /// lock and knows, once it holds the lock, whether a dial ended while
    /// it waited.
    dials: AtomicU64,
    transport_hook: Option<TransportStateHook>,
    /// Locked before `live` and never while the hook runs.
    hook_slot: Mutex<HookSlot>,
    /// Held by the one thread that runs the hook.
    notify_lock: Mutex<()>,
    /// A pinned channel sends on this one connection and never dials.
    pinned: Option<Connection>,
    /// Optional peer address pinned on TCP dials and redials (used by siblings).
    dial_pin: Option<SocketAddr>,
    /// Encode siblings pinned to the live peer; `None` where none may be dialled. Locked before
    /// `live`: `next_sibling` reads the peer under it, `dial` retires a stale pool under it.
    siblings: Option<Mutex<Option<SiblingPool>>>,
    #[cfg(feature = "test-util")]
    custom_dial: Option<CustomDial>,
}

impl Channel {
    /// Build an unconnected channel that dials and re-dials through `connector`.
    #[cfg(feature = "test-util")]
    pub fn from_connector<F, Fut, IO>(connector: F) -> Self
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = IoResult<IO>> + Send + 'static,
        IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let origin = Uri::from_static("http://in-memory.invalid");
        let peer = peer_of(&origin);
        let connector = Arc::new(connector);
        let custom_dial: CustomDial = Arc::new(move |deadline, owner| {
            let connector = Arc::clone(&connector);
            let peer = peer.clone();
            Box::pin(
                async move { connection::connect_with(&*connector, &peer, deadline, owner).await },
            )
        });
        let shared = Arc::new(Shared {
            origin,
            authorization: None,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            tls: None,
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(None),
            dials: AtomicU64::new(0),
            transport_hook: None,
            hook_slot: Mutex::default(),
            notify_lock: Mutex::new(()),
            pinned: None,
            dial_pin: None,
            siblings: None,
            custom_dial: Some(custom_dial),
        });
        Self {
            shared,
            policy: None,
        }
    }

    /// Connect a channel eagerly through `connector`, reusing it on redials.
    #[cfg(feature = "test-util")]
    pub async fn connect_with_connector<F, Fut, IO>(connector: F) -> Result<Self, BoxError>
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = IoResult<IO>> + Send + 'static,
        IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let channel = Self::from_connector(connector);
        channel.shared.dial().await?;
        Ok(channel)
    }

    /// Connect a channel over one in-memory stream; subsequent redials fail with `NotConnected`.
    #[cfg(feature = "test-util")]
    pub async fn connect_io<IO>(io: IO) -> Result<Self, BoxError>
    where
        IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let slot = Mutex::new(Some(io));
        Self::connect_with_connector(move || {
            let io = lock_ignoring_poison(&slot).take();
            let closed = || IoError::new(ErrorKind::NotConnected, "in-memory transport closed");
            std::future::ready(io.ok_or_else(closed))
        })
        .await
    }

    /// A channel to `endpoint` that dials on its first call.
    #[cfg(test)]
    pub(crate) fn unconnected(endpoint: &str, connect_timeout: Duration) -> Result<Self, BoxError> {
        Self::unconnected_with(endpoint, connect_timeout, &EngineDial::default())
    }

    /// A channel to `endpoint` that dials on its first call, every call
    /// carrying the API key of `dial`.
    #[cfg(test)]
    pub(crate) fn unconnected_with(
        endpoint: &str,
        connect_timeout: Duration,
        dial: &EngineDial,
    ) -> Result<Self, BoxError> {
        Self::unconnected_with_tls(endpoint, connect_timeout, dial, None)
    }

    pub(crate) fn unconnected_with_tls(
        endpoint: &str,
        connect_timeout: Duration,
        dial: &EngineDial,
        tls: Option<GrpcTlsConfig>,
    ) -> Result<Self, BoxError> {
        let key = checked_key(dial)?.map(Arc::as_ref);
        let hook = dial.transport_hook().cloned();
        let shared = Shared::unconnected_tls(endpoint, connect_timeout, key, tls, hook)?;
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

    /// The next of this channel's `count` sibling connections, round-robin, under this handle's
    /// send policy. The first call with `count > 0` sizes the pool for every clone, earlier ones
    /// included; each sibling dials lazily, pins to the primary's live peer, and reports to no
    /// transport hook. Non-pooling, off-TCP, unconnected/closed-primary, or `count == 0` channels
    /// return `self.clone()`.
    pub(crate) fn next_sibling(&self, count: usize) -> Self {
        let Some(siblings) = self.shared.siblings.as_ref().filter(|_| count > 0) else {
            return self.clone();
        };
        let mut guard = lock_ignoring_poison(siblings);
        let Some(peer) = self.peer_addr() else {
            *guard = None;
            return self.clone();
        };
        let pool = match guard.as_ref() {
            Some(existing) if existing.peer == peer => existing,
            _ => guard.insert(SiblingPool {
                peer,
                slots: (0..count)
                    .map(|_| self.shared.new_sibling(peer))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                next: AtomicUsize::new(0),
            }),
        };
        let index = pool.next.fetch_add(1, Ordering::Relaxed) % pool.slots.len();
        Self {
            shared: Arc::clone(&pool.slots[index]),
            policy: self.policy.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn sibling_pool_initialized(&self) -> bool {
        self.shared
            .siblings
            .as_ref()
            .is_some_and(|s| lock_ignoring_poison(s).is_some())
    }

    /// The remote socket address of the live connection; `None` without one, or off TCP.
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.shared
            .pinned
            .clone()
            .or_else(|| self.shared.live())
            .filter(|conn| !conn.end.closed.load(Ordering::Acquire))
            .and_then(|conn| conn.end.peer_addr.get().copied())
    }

    /// The `smg-instance-id` that the peer's health check answers with on this channel's live
    /// connection; `Ok(None)` when the peer names no instance. It does not connect: when no
    /// connection is live it fails at once, so a caller that needs one makes a call first.
    pub async fn probe_instance_id(&self) -> Result<Option<String>, tonic::Status> {
        let connection = match &self.shared.pinned {
            Some(pinned) => pinned.clone(),
            None => self.shared.live().ok_or_else(|| {
                tonic::Status::unavailable("channel has no live connection to probe")
            })?,
        };
        let deadline = RequestDeadline::after(self.shared.connect_timeout);
        let id = tokio::time::timeout_at(deadline.at(), self.probe_id(connection))
            .await
            .unwrap_or_else(|_| {
                Err(tonic::Status::deadline_exceeded("identity probe timed out"))
            })?;
        Ok(id.and_then(|value| value.to_str().ok().map(str::to_owned)))
    }

    async fn probe_id(&self, connection: Connection) -> Result<Option<HeaderValue>, tonic::Status> {
        let body = tonic::body::Body::new(Full::new(Bytes::from_static(&[0; 5])));
        let request = Request::post("/grpc.health.v1.Health/Check")
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .body(body)
            .map_err(|e| tonic::Status::internal(e.to_string()))?;
        let mut pinned = Self {
            shared: self.shared.new_pinned(connection),
            policy: self.policy.clone(),
        };
        let response = pinned
            .call(request)
            .await
            .map_err(tonic::Status::from_error)?;
        let http = response.status();
        let id = response
            .headers()
            .get(INSTANCE_ID_METADATA_KEY)
            .filter(|v| !v.is_empty())
            .cloned();
        let mut code = response
            .headers()
            .get(&GRPC_STATUS)
            .map(|v| Code::from_bytes(v.as_bytes()));
        if code.is_none() && !response.body().is_end_stream() {
            let collected = Limited::new(response.into_body(), MAX_PROBE_BODY_BYTES)
                .collect()
                .await
                .map_err(|e| {
                    if e.is::<LengthLimitError>() {
                        tonic::Status::unavailable(e.to_string())
                    } else {
                        tonic::Status::from_error(e)
                    }
                })?;
            code = collected
                .trailers()
                .and_then(|t| t.get(&GRPC_STATUS))
                .map(|v| Code::from_bytes(v.as_bytes()));
        }
        let code = code.or(match http {
            StatusCode::NOT_FOUND => Some(Code::Unimplemented),
            StatusCode::FORBIDDEN => Some(Code::PermissionDenied),
            _ => None,
        });
        match code {
            Some(Code::Ok) => Ok(id),
            Some(Code::Unimplemented | Code::NotFound | Code::PermissionDenied) => Ok(None),
            Some(other) => Err(tonic::Status::unavailable(format!(
                "identity probe answered gRPC status {other:?}"
            ))),
            None => Err(tonic::Status::unavailable(format!(
                "identity probe answered HTTP {} without grpc-status",
                http.as_u16()
            ))),
        }
    }
}

/// `endpoint` as the origin of a channel's calls: an `http://` or `https://` URI with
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
/// `https://` (`grpcs://`) requires TLS configuration (`has_tls`).
fn origin_of(endpoint: &str, has_tls: bool) -> Result<Uri, BoxError> {
    let origin: Uri = normalize_grpc_endpoint(endpoint).parse()?;
    match (origin.scheme_str(), has_tls) {
        (Some("http"), _) | (Some("https"), true) => {}
        (Some("https"), false) => {
            return Err(format!("{}: TLS config required", peer_of(&origin)).into())
        }
        _ => return Err(format!("{}: unsupported scheme", peer_of(&origin)).into()),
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

/// Whether `reason` from a stock gRPC channel connect is independent of the worker's API key.
pub fn is_key_independent_connect_failure(reason: &str) -> bool {
    reason != INVALID_KEY
}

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

pub(super) fn port_of(origin: &Uri) -> u16 {
    let https = origin.scheme_str() == Some("https");
    origin.port_u16().unwrap_or(if https { 443 } else { 80 })
}

/// What the diagnostics call `origin`'s peer: host and port, never the
/// origin whole (a worker URL may carry userinfo, which no log line or
/// error gets).
fn peer_of(origin: &Uri) -> String {
    format!("{}:{}", origin.host().unwrap_or_default(), port_of(origin))
}

impl Shared {
    pub(crate) fn unconnected(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
    ) -> Result<Arc<Self>, BoxError> {
        Self::unconnected_tls(endpoint, connect_timeout, key, None, None)
    }

    fn unconnected_tls(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
        tls: Option<GrpcTlsConfig>,
        transport_hook: Option<TransportStateHook>,
    ) -> Result<Arc<Self>, BoxError> {
        let origin = origin_of(endpoint, tls.is_some())?;
        let tls = if let (Some("https"), Some(cfg)) = (origin.scheme_str(), tls) {
            let host = origin.host().unwrap_or_default().trim_matches(['[', ']']);
            let sni = cfg
                .sni_override
                .map_or_else(|| ServerName::try_from(host.to_owned()), Ok)
                .map_err(|_| format!("{}: invalid TLS server name", peer_of(&origin)))?;
            Some(TlsDial(cfg.connector, sni))
        } else {
            None
        };
        Ok(Arc::new(Self {
            origin,
            authorization: key.map(bearer).transpose()?,
            connect_timeout,
            tls,
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(None),
            dials: AtomicU64::new(0),
            transport_hook,
            hook_slot: Mutex::default(),
            notify_lock: Mutex::new(()),
            pinned: None,
            dial_pin: None,
            siblings: Some(Mutex::new(None)),
            #[cfg(feature = "test-util")]
            custom_dial: None,
        }))
    }

    /// Stores `notice` in the slot, then runs the hook for it under `notify_lock`. A notice from
    /// inside the hook is left to the call that runs the hook, and one that a newer notice replaced
    /// or settled is not delivered, so a caller runs the hook for its own notices only.
    fn notify(&self, notice: TransportNotice<'_>) {
        let Some(hook) = &self.transport_hook else {
            return;
        };
        let current = std::thread::current().id();
        {
            let mut slot = lock_ignoring_poison(&self.hook_slot);
            let confirmed = match notice {
                TransportNotice::ConnectionFailed(end) => {
                    if !self.is_live(end) || end.failed_reported.swap(true, Ordering::AcqRel) {
                        return;
                    }
                    None
                }
                TransportNotice::ConnectionConfirmed { end, epoch } => {
                    if !self.stands(end, epoch) || !end.try_confirm(epoch) {
                        return;
                    }
                    Some(Confirmation {
                        thread: current,
                        end: Arc::clone(end),
                        epoch: epoch + 1,
                    })
                }
                TransportNotice::DialFailed => {
                    if let Some(live) = self.live() {
                        live.end.advance_unconfirmed_epoch();
                    }
                    None
                }
            };
            if confirmed.is_none() {
                slot.failed = Some(current);
            }
            slot.confirmed = confirmed;
            if slot.running == Some(current) {
                return;
            }
        }
        let turn = lock_ignoring_poison(&self.notify_lock);
        let mut panic = None;
        while let Some(state) = self.take_notice(current) {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| hook(state))) {
                if panic.is_none() {
                    panic = Some(payload);
                } else {
                    release_panic_payload(payload);
                }
            }
        }
        drop(turn);
        if let Some(payload) = panic {
            resume_unwind(payload);
        }
    }

    /// The state that `thread` has to give the hook, which it runs until this returns `None`. Only
    /// a delivered confirmation settles the failure before it: a waiting one can still fall.
    fn take_notice(&self, thread: ThreadId) -> Option<TransportState> {
        let mut slot = lock_ignoring_poison(&self.hook_slot);
        let confirmed = slot
            .confirmed
            .take_if(|at| at.thread == thread)
            .is_some_and(|at| self.stands(&at.end, at.epoch));
        let failed = slot.failed.take_if(|failed| confirmed || *failed == thread);
        let state = if confirmed {
            Some(TransportState::Connected)
        } else {
            failed.map(|_| TransportState::Failed)
        };
        slot.running = state.is_some().then_some(thread);
        state
    }

    fn is_live(&self, end: &Arc<End>) -> bool {
        self.live().is_some_and(|live| Arc::ptr_eq(&live.end, end))
    }

    /// Whether `end` is the live connection, has not ended, and is still in `epoch`.
    fn stands(&self, end: &Arc<End>, epoch: u64) -> bool {
        self.is_live(end)
            && !end.closed.load(Ordering::Acquire)
            && !end.failed_reported.load(Ordering::Acquire)
            && end.is_at_epoch(epoch)
    }

    fn new_pinned(&self, conn: Connection) -> Arc<Self> {
        Arc::new(Self {
            origin: self.origin.clone(),
            authorization: self.authorization.clone(),
            connect_timeout: self.connect_timeout,
            tls: None,
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(None),
            dials: AtomicU64::new(0),
            transport_hook: None,
            hook_slot: Mutex::default(),
            notify_lock: Mutex::new(()),
            pinned: Some(conn),
            dial_pin: None,
            siblings: None,
            #[cfg(feature = "test-util")]
            custom_dial: None,
        })
    }

    /// Unconnected sibling sharing origin, auth, timeout, and TLS, pinned to `dial_pin`. Omits
    /// `transport_hook` because worker liveness reads the hook as one primary transport, so
    /// sibling churn must not fail the worker nor sibling success clear a primary failure.
    fn new_sibling(&self, dial_pin: SocketAddr) -> Arc<Self> {
        Arc::new(Self {
            origin: self.origin.clone(),
            authorization: self.authorization.clone(),
            connect_timeout: self.connect_timeout,
            tls: self
                .tls
                .as_ref()
                .map(|TlsDial(connector, sni)| TlsDial(connector.clone(), sni.clone())),
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(None),
            dials: AtomicU64::new(0),
            transport_hook: None,
            hook_slot: Mutex::default(),
            notify_lock: Mutex::new(()),
            pinned: None,
            dial_pin: Some(dial_pin),
            siblings: None,
            #[cfg(feature = "test-util")]
            custom_dial: None,
        })
    }

    fn live(&self) -> Option<Connection> {
        lock_ignoring_poison(&self.live).clone()
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one a dial under the
    /// call gives.
    async fn ready(self: &Arc<Self>) -> Result<Connection, BoxError> {
        if let Some(mut live) = self.live() {
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
                return Ok(live);
            }
        }
        let mut connection = self.connected().await?;
        poll_fn(|cx| connection.requests.poll_ready(cx))
            .await
            .map_err(|e| connection.end.failure(e))?;
        Ok(connection)
    }

    async fn connected(self: &Arc<Self>) -> Result<Connection, BoxError> {
        let dials_before = self.dials.load(Ordering::Acquire);
        let mut last_dial = self.dial.lock().await;
        if let Some(mut live) = self.live() {
            // Alive unless h2 says the connection is gone: a connection at
            // the peer's concurrency limit is alive and queues the call.
            let mut probe = Context::from_waker(Waker::noop());
            if !matches!(live.requests.poll_ready(&mut probe), Poll::Ready(Err(_))) {
                return Ok(live);
            }
        }
        // A dial that failed while this caller waited for the lock is its answer too, so queued
        // callers pay one connect timeout between them.
        let dialled_meanwhile = self.dials.load(Ordering::Acquire) != dials_before;
        if let (true, Some(failure)) = (dialled_meanwhile, last_dial.as_ref()) {
            return Err(ConnectError(std::io::Error::other(failure.clone()).into()).into());
        }
        let dialled = self.dial().await;
        *last_dial = dialled
            .as_ref()
            .err()
            .map(|error| DialFailure::replay_of(error.as_ref()));
        self.dials.fetch_add(1, Ordering::Release);
        Ok(dialled.map_err(ConnectError)?)
    }

    /// Dials the origin and publishes the connection to the clones.
    async fn dial(self: &Arc<Self>) -> Result<Connection, BoxError> {
        let owner = self.transport_hook.is_some().then(|| Arc::downgrade(self));
        let dial_deadline = RequestDeadline::after(self.connect_timeout);
        #[cfg(feature = "test-util")]
        let dialled = if let Some(custom_dial) = &self.custom_dial {
            custom_dial(dial_deadline, owner).await
        } else {
            connection::connect(
                &self.origin,
                dial_deadline,
                self.tls.as_ref(),
                self.dial_pin,
                owner,
            )
            .await
        };
        #[cfg(not(feature = "test-util"))]
        let dialled = connection::connect(
            &self.origin,
            dial_deadline,
            self.tls.as_ref(),
            self.dial_pin,
            owner,
        )
        .await;
        let connection = dialled.inspect_err(|_| self.notify(TransportNotice::DialFailed))?;
        let previous = {
            let mut siblings_guard = self.siblings.as_ref().map(lock_ignoring_poison);
            let previous = lock_ignoring_poison(&self.live).replace(connection.clone());
            if let Some(guard) = siblings_guard.as_mut() {
                if guard
                    .as_ref()
                    .is_some_and(|pool| Some(pool.peer) != connection.end.peer_addr.get().copied())
                {
                    **guard = None;
                }
            }
            previous
        };
        fence(Ordering::SeqCst);
        if connection.end.closed.load(Ordering::Acquire) {
            self.notify(TransportNotice::ConnectionFailed(&connection.end));
        }
        if previous.is_some() {
            info!(
                "re-dialled {} after its connection ended",
                peer_of(&self.origin)
            );
        }
        Ok(connection)
    }
}

/// The write and the head are polled together so a peer that answers before reading the whole
/// request is heard.
async fn exchange(
    response: client::ResponseFuture,
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    end: Arc<End>,
    confirm: Option<ConfirmToken>,
    ended: bool,
    detach_write: bool,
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
    let confirm = confirm.filter(|token| {
        end.is_at_epoch(token.epoch)
            && parts.status == 200
            && !stream.is_end_stream()
            && !parts.headers.get(&GRPC_STATUS).is_some_and(|s| {
                matches!(
                    Code::from_bytes(s.as_bytes()),
                    Code::Unavailable | Code::Unknown | Code::Cancelled | Code::Aborted
                )
            })
    });
    let allow_compressed = confirm.is_some()
        && parts
            .headers
            .get("grpc-encoding")
            .is_some_and(|v| v != "identity");
    if redact_grpc_status(&mut parts.headers) || stream.is_end_stream() {
        write = None;
    }
    let write = write.map(|mut pending| {
        if detach_write {
            // Bidirectional realtime sessions must keep flushing appends, cancels, and closes even
            // while a slow reader pauses polling `RecvBody` (which withholds h2 receive credit).
            let (error_tx, error) = oneshot::channel();
            pending.body_error = Some(error_tx);
            #[expect(
                clippy::disallowed_methods,
                reason = "aborted by AbortOnDrop when RecvBody drops; decouples bidi writes from receive polling"
            )]
            let handle = tokio::spawn(pending);
            WriteDriver::Detached {
                _guard: AbortOnDrop(handle.abort_handle()),
                error,
            }
        } else {
            WriteDriver::Inline(pending)
        }
    });
    let body = RecvBody {
        stream,
        write,
        end,
        confirm,
        framing: GrpcFraming {
            allow_compressed,
            ..Default::default()
        },
    };
    Ok(Response::from_parts(parts, body))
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
    /// Set for detached writers so body errors are published before `RST_STREAM(CANCEL)`.
    body_error: Option<oneshot::Sender<BoxError>>,
}

impl BodyWrite {
    fn new(stream: SendStream<Bytes>, body: tonic::body::Body) -> Self {
        Self {
            stream,
            body,
            next: None,
            pending: None,
            started: false,
            body_error: None,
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
                    let error: BoxError = e.into();
                    if let Some(tx) = this.body_error.take() {
                        debug!(%error, "realtime session request body failed; stream reset");
                        let _ = tx.send(error);
                        this.stream.send_reset(Reason::CANCEL);
                        return Poll::Ready(Err(Unwritten::Stream));
                    }
                    this.stream.send_reset(Reason::CANCEL);
                    return Poll::Ready(Err(Unwritten::Body(error)));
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
        match &mut this.write {
            Some(WriteDriver::Inline(write)) => match Pin::new(write).poll(cx) {
                Poll::Ready(Ok(()) | Err(Unwritten::Stream)) => this.write = None,
                Poll::Ready(Err(Unwritten::Body(e))) => {
                    this.write = None;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Pending => {}
            },
            Some(WriteDriver::Detached { error, .. }) => match Pin::new(error).poll(cx) {
                Poll::Ready(Ok(e)) => {
                    this.write = None;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(Err(_)) => this.write = None,
                Poll::Pending => {}
            },
            None => {}
        }
        if let Some(data) = ready!(this.stream.poll_data(cx)) {
            let data = data.map_err(|e| this.end.failure(e))?;
            this.stream
                .flow_control()
                .release_capacity(data.len())
                .map_err(|e| this.end.failure(e))?;
            if this.confirm.is_some() && !data.is_empty() {
                this.framing.feed(&data);
            }
            return Poll::Ready(Some(Ok(Frame::data(data))));
        }
        match ready!(this.stream.poll_trailers(cx)).map_err(|e| this.end.failure(e))? {
            Some(mut trailers) => {
                if this.framing.is_complete()
                    && trailers
                        .get(&GRPC_STATUS)
                        .is_some_and(|s| Code::from_bytes(s.as_bytes()) == Code::Ok)
                {
                    if let Some(token) = this.confirm.take() {
                        if let Some(shared) = token.shared.upgrade() {
                            shared.notify(TransportNotice::ConnectionConfirmed {
                                end: &this.end,
                                epoch: token.epoch,
                            });
                        }
                    }
                }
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
