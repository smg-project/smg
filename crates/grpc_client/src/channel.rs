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
    collections::VecDeque,
    fmt,
    future::{poll_fn, Future},
    pin::{pin, Pin},
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, PoisonError, TryLockError, Weak,
    },
    task::{ready, Context, Poll, Waker},
    time::Duration,
};

use h2::{client, Reason, RecvStream, SendStream};
use http_body::Frame;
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
use tokio::{sync::watch, time::Instant};
use tokio_rustls::TlsConnector;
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

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout, TlsDial, ALPN_H2};
use crate::RequestDeadline;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

static GRPC_STATUS: HeaderName = HeaderName::from_static("grpc-status");

/// Without its own bound, a dial to a black-holing peer sits in `SYN_SENT` until the kernel gives
/// up, about 127s with default `tcp_syn_retries`.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

const USER_AGENT_VALUE: &str = concat!("smg-grpc-client/", env!("CARGO_PKG_VERSION"));

/// A dead connection is re-dialled by a single-flight dial task that outlives a cancelled caller;
/// concurrent callers share that dial's connection or failure.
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
    confirm: Option<(Weak<Shared>, u64)>,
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

    /// Always ready because tonic's generated clients report readiness errors as `Unknown` without
    /// source; a dead connection is re-dialled by a single-flight task that outlives dropped calls.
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
        let confirm = (self.shared.transport_hook.is_some()
            && !path.ends_with("/SubscribeKvEvents")
            && !path.ends_with("/HealthCheck")
            && !path.starts_with("/grpc.health.v1.Health/")
            && !path.ends_with("/GetLoads")
            && !path.ends_with("/Generate"))
        .then(|| Arc::downgrade(&self.shared));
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
            let g = connection.end.confirm_gen.load(Ordering::Acquire);
            let confirm = confirm.filter(|_| g & 1 == 0).map(|w| (w, g));
            let (response, stream) = connection
                .requests
                .send_request(request, ended)
                .map_err(|e| connection.end.failure(e))?;
            exchange(response, stream, body, connection.end, confirm, ended).await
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

/// Grace beyond `connect_timeout` so a live dial delivers its own error before waiters evict it.
const DIAL_SLOT_GRACE: Duration = Duration::from_millis(50);

/// Where a dial task writes its outcome. The waiters share a failure as `Arc<ConnectError>`: it
/// reads as the dial's error, and that error is its source.
type DialTx = watch::Sender<Option<Result<Connection, Arc<ConnectError>>>>;

struct DialSlot {
    id: u64,
    live_gen: u64,
    dial_deadline: Instant,
    evict_at: Instant,
    /// `None` until the dial task ends the slot: it writes the outcome under `slots`.
    rx: watch::Receiver<Option<Result<Connection, Arc<ConnectError>>>>,
    task: tokio::task::JoinHandle<()>,
    pinned: Option<tokio::runtime::Id>,
    runtime: tokio::runtime::Id,
    timed_out: AtomicBool,
}

fn unpoison<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn is_dead(c: &mut Connection) -> bool {
    let mut cx = Context::from_waker(Waker::noop());
    matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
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
    /// The generation of `live`, counted under `live` each time `live` is replaced: the one a
    /// failed dial compares in `notify`. A send after the unlock wakes waiters on every slot.
    published: watch::Sender<u64>,
    /// The dials under way. A slot leaves under this lock with its outcome or `timed_out`
    /// written, and a dial task makes its connection `live` in that same step. Never held across
    /// `.await`, a send that wakes waiters, or a transport hook. Order: `slots` -> `live`.
    slots: Mutex<Vec<Arc<DialSlot>>>,
    /// Dial slot ids, incremented on each spawn. A dial task publishes to `live` only under
    /// `slots` with its id still there, so an evicted dial never overwrites `live`.
    dials: AtomicU64,
    transport_hook: Option<TransportStateHook>,
    /// The turn of the one thread that delivers `events` to the hook, holding no other lock.
    notify_lock: Mutex<()>,
    /// Transport states in the order `notify` decided them, until the hook has heard them.
    events: Mutex<VecDeque<TransportState>>,
    #[cfg(feature = "test-util")]
    custom_dial: Option<CustomDial>,
    #[cfg(test)]
    dial: Arc<tokio::sync::Mutex<()>>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        unpoison(&self.slots).drain(..).for_each(|s| s.task.abort());
    }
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
            published: watch::Sender::new(0),
            slots: Mutex::default(),
            dials: AtomicU64::new(0),
            transport_hook: None,
            notify_lock: Mutex::new(()),
            events: Mutex::default(),
            custom_dial: Some(custom_dial),
            #[cfg(test)]
            dial: Arc::default(),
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
            let io = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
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
            published: watch::Sender::new(0),
            slots: Mutex::default(),
            dials: AtomicU64::new(0),
            transport_hook,
            notify_lock: Mutex::new(()),
            events: Mutex::default(),
            #[cfg(feature = "test-util")]
            custom_dial: None,
            #[cfg(test)]
            dial: Arc::default(),
        }))
    }

    /// Decides one transport state and queues it, both under `events`, then delivers the queue
    /// under `notify_lock` alone, one thread at a time: the hook hears the states in the order
    /// they were decided, and one raised inside the hook waits for the hook to return. `g` is
    /// the `confirm_gen` a `Connected` was read at or, with no `end`, the generation of `live`
    /// at which the failed dial started.
    fn notify(&self, end: Option<&Arc<End>>, state: TransportState, g: u64) {
        if let Some(hook) = &self.transport_hook {
            let mut q = unpoison(&self.events);
            match end {
                Some(e) if self.live().is_some_and(|l| Arc::ptr_eq(&l.end, e)) => match state {
                    TransportState::Failed if !e.failed_reported.swap(true, Ordering::AcqRel) => {}
                    TransportState::Connected
                        if !e.closed.load(Ordering::Acquire)
                            && !e.failed_reported.load(Ordering::Acquire)
                            && e.confirm_gen
                                .compare_exchange(g, g + 1, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok() => {}
                    _ => return,
                },
                Some(_) => return,
                None => {
                    if let Some(l) = unpoison(&self.live).as_mut() {
                        if *self.published.borrow() != g && !is_dead(l) {
                            return;
                        }
                        let next = (l.end.confirm_gen.load(Ordering::Acquire) + 2) & !1;
                        l.end.confirm_gen.store(next, Ordering::Release);
                    }
                }
            }
            q.push_back(state);
            drop(q);
            let pop = || unpoison(&self.events).pop_front();
            while !unpoison(&self.events).is_empty() {
                let turn = self.notify_lock.try_lock();
                if matches!(turn, Err(TryLockError::WouldBlock)) {
                    return;
                }
                while let Some(next) = pop() {
                    hook(next);
                }
            }
        }
    }

    fn evict_slot(slot: &DialSlot) -> bool {
        let active = slot.rx.has_changed().is_ok();
        slot.timed_out.fetch_or(active, Ordering::Release);
        slot.task.abort();
        active
    }

    /// Claims slot `id`: `end` runs on it under `slots` as it leaves, so whoever finds the slot
    /// gone can read how it ended.
    fn take_slot<T>(&self, id: u64, end: impl FnOnce(&DialSlot) -> T) -> Option<T> {
        let mut cur = unpoison(&self.slots);
        let p = cur.iter().position(|e| e.id == id)?;
        Some(end(&cur.swap_remove(p)))
    }

    fn live(&self) -> Option<Connection> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one the single-flight dial
    /// task gives; that task outlives a caller that gives up.
    async fn ready(self: &Arc<Self>) -> Result<Connection, BoxError> {
        if let Some(mut live) = self.live().filter(connection::usable_on_current) {
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
                return Ok(live);
            }
        }
        let mut connection = self.connected().await?;
        let mut redialed = false;
        while let Err(e) = poll_fn(|cx| connection.requests.poll_ready(cx)).await {
            let prev = Arc::clone(&connection.end);
            connection = match Self::usable(self.live().as_ref()) {
                Some(newer) => newer,
                None if !std::mem::replace(&mut redialed, true) => self.connected().await?,
                None => return Err(connection.end.failure(e)),
            };
            debug_assert!(!Arc::ptr_eq(&connection.end, &prev));
        }
        Ok(connection)
    }

    async fn connected(self: &Arc<Self>) -> Result<Connection, BoxError> {
        let (mut retried, mut migrating, mut retained) = (false, false, Vec::new());
        let cur_rt = || tokio::runtime::Handle::current().id();
        let abort = |msg| DialFailure::aborted(&peer_of(&self.origin), msg).into();
        let timed_out = |s: &Arc<DialSlot>| s.timed_out.load(Ordering::Acquire);
        'acquire: loop {
            let (mut rt, mut p, mut ev) = (cur_rt(), self.published.subscribe(), Vec::new());
            let step = {
                let mut cur = unpoison(&self.slots);
                if let Some(live) = self.live_or_retained(&retained) {
                    return Ok(live);
                }
                let now = Instant::now();
                let gone = |e: &mut Arc<DialSlot>| e.rx.has_changed().is_err() || now >= e.evict_at;
                ev.extend(cur.extract_if(.., gone).filter(|e| Self::evict_slot(e)));
                if let Some(err) = self.retained_failure(&retained, rt) {
                    Err(err)
                } else if let Some(s) = cur
                    .iter()
                    .find(|e| e.pinned.is_none_or(|id| id == rt) && now < e.dial_deadline)
                {
                    Ok(Arc::clone(s))
                } else if migrating && std::mem::replace(&mut retried, true) {
                    Err(if retained.last().is_some_and(timed_out) {
                        self.timeout_err()
                    } else {
                        abort("dial produced a connection on another runtime")
                    })
                } else {
                    let s = Arc::new(self.spawn_dial(rt));
                    cur.push(Arc::clone(&s));
                    Ok(s)
                }
            };
            for e in ev {
                self.notify(None, TransportState::Failed, e.live_gen);
            }
            let slot = step?;
            migrating = false;
            let mut rx = slot.rx.clone();
            loop {
                let mut w = pin!(tokio::time::timeout_at(slot.evict_at, async {
                    tokio::select! {
                        _ = rx.wait_for(Option::is_some) => false,
                        Ok(()) = p.changed() => true,
                    }
                }));
                let waited = poll_fn(|cx| {
                    if cur_rt() != rt {
                        return Poll::Ready(None);
                    }
                    w.as_mut().poll(cx).map(Some)
                })
                .await;
                if matches!(waited, Some(Ok(false) | Err(_))) {
                    if !(slot.rx.borrow().is_none() && slot.rx.has_changed().is_ok()) {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                debug_assert!(waited.is_some() || cur_rt() != rt);
                rt = cur_rt();
                if let Some(live) = self.live_or_retained(&retained) {
                    return Ok(live);
                } else if matches!(waited, Some(Ok(true))) {
                    continue;
                } else if let Some(Err(failure)) = slot.rx.borrow().clone() {
                    return Err(ConnectError(Box::new(failure)).into());
                } else if slot.pinned.is_some_and(|id| id != rt) {
                    retained.retain(|s| s.id != slot.id);
                    retained.push(Arc::clone(&slot));
                    migrating = true;
                    continue 'acquire;
                } else if waited.is_some() {
                    break;
                }
            }
            if self.take_slot(slot.id, Self::evict_slot) == Some(true) {
                self.notify(None, TransportState::Failed, slot.live_gen);
            }
            let outcome = rx.borrow().clone();
            if let Some(res) = self.live_or_retained(&retained).map(Ok).or(outcome) {
                return res.map_err(|f| ConnectError(Box::new(f)).into());
            }
            let exhausted = std::mem::replace(&mut retried, true);
            if timed_out(&slot) && (slot.runtime == rt || exhausted) {
                return Err(self.timeout_err());
            } else if exhausted {
                return Err(abort("dial ended without an outcome"));
            }
        }
    }

    fn spawn_dial(self: &Arc<Self>, runtime: tokio::runtime::Id) -> DialSlot {
        let id = self.dials.fetch_add(1, Ordering::AcqRel) + 1;
        let deadline = RequestDeadline::after(self.connect_timeout);
        let (dial_deadline, grace) = (deadline.at(), self.connect_timeout.min(DIAL_SLOT_GRACE));
        let evict_at = dial_deadline.checked_add(grace).unwrap_or(dial_deadline);
        let ((tx, rx), live_gen) = (watch::channel(None), *self.published.borrow());
        let (weak, origin, tls) = (Arc::downgrade(self), self.origin.clone(), self.tls.clone());
        let owner = self.transport_hook.is_some().then(|| weak.clone());
        #[cfg(feature = "test-util")]
        let custom_dial = self.custom_dial.clone();
        #[cfg(test)]
        let gate = Arc::clone(&self.dial);
        #[expect(clippy::disallowed_methods, reason = "bounded by deadline")]
        let task = tokio::spawn(async move {
            #[cfg(test)]
            drop(gate.lock().await);
            #[cfg(feature = "test-util")]
            let outcome = match custom_dial {
                Some(d) => d(deadline, owner).await,
                None => connection::connect(&origin, deadline, tls.as_ref(), owner).await,
            };
            #[cfg(not(feature = "test-util"))]
            let outcome = connection::connect(&origin, deadline, tls.as_ref(), owner).await;
            if let Some(shared) = weak.upgrade() {
                shared.finish_dial(id, outcome, &tx);
            }
        });
        DialSlot {
            id,
            live_gen,
            dial_deadline,
            evict_at,
            rx,
            task,
            pinned: connection::current_thread_runtime_id(),
            runtime,
            timed_out: AtomicBool::new(false),
        }
    }

    /// A dial task's last step. Under `slots` its slot leaves, the outcome becomes readable and
    /// a connection becomes `live`, all at once. After the unlock comes the hook, then the
    /// wakeup; a waiter that its own deadline wakes first reads the outcome and goes.
    fn finish_dial(&self, id: u64, outcome: Result<Connection, BoxError>, tx: &DialTx) {
        let done = self.take_slot(id, |slot| {
            let res = outcome.map(|c| self.commit_live(c));
            let res = res.map_err(|e| Arc::new(ConnectError(e)));
            // `false`: readable at once, no wakeup under the lock.
            tx.send_if_modified(|o| o.replace(res.clone()).is_some());
            res.map_err(|_| slot.live_gen)
        });
        match done {
            Some(Ok(c)) => self.after_publish(&c),
            Some(Err(g)) => self.notify(None, TransportState::Failed, g),
            None => {}
        }
        tx.send_modify(|_| ());
    }

    /// Dials the origin and publishes the connection to the clones.
    async fn dial(self: &Arc<Self>) -> Result<Connection, BoxError> {
        let owner = self.transport_hook.is_some().then(|| Arc::downgrade(self));
        let dial_deadline = RequestDeadline::after(self.connect_timeout);
        #[cfg(feature = "test-util")]
        let dialled = if let Some(custom_dial) = &self.custom_dial {
            custom_dial(dial_deadline, owner).await
        } else {
            connection::connect(&self.origin, dial_deadline, self.tls.as_ref(), owner).await
        };
        #[cfg(not(feature = "test-util"))]
        let dialled =
            connection::connect(&self.origin, dial_deadline, self.tls.as_ref(), owner).await;
        let connection = dialled.inspect_err(|_| self.notify(None, TransportState::Failed, 0))?;
        let connection = self.commit_live(connection);
        self.after_publish(&connection);
        Ok(connection)
    }

    /// After `commit_live` and outside every lock: reports a connection that closed before it
    /// was live, then wakes the waiters on every slot.
    fn after_publish(&self, connection: &Connection) {
        fence(Ordering::SeqCst);
        if connection.end.closed.load(Ordering::Acquire) {
            self.notify(Some(&connection.end), TransportState::Failed, 0);
        }
        self.published.send_modify(|_| ());
    }

    /// Makes `connection` live unless a usable one is, and counts the generation with it; no
    /// wakeup. A dial task calls it under `slots`.
    fn commit_live(&self, connection: Connection) -> Connection {
        let mut live = unpoison(&self.live);
        if let Some(existing) = Self::usable(live.as_ref()) {
            return existing;
        }
        if live.replace(connection.clone()).is_some() {
            info!(
                "re-dialled {} after its connection ended",
                peer_of(&self.origin)
            );
        }
        self.published.send_if_modified(|n| {
            *n = n.wrapping_add(1);
            false
        });
        connection
    }

    fn timeout_err(&self) -> BoxError {
        let err = DialFailure::timed_out(&peer_of(&self.origin), self.connect_timeout);
        ConnectError(err.into()).into()
    }

    fn live_or_retained(&self, r: &[Arc<DialSlot>]) -> Option<Connection> {
        let ok = |s: &Arc<DialSlot>| Self::usable(s.rx.borrow().as_ref()?.as_ref().ok());
        Self::usable(self.live().as_ref()).or_else(|| r.iter().rev().find_map(ok))
    }

    fn retained_failure(&self, r: &[Arc<DialSlot>], rt: tokio::runtime::Id) -> Option<BoxError> {
        let err = |s: &Arc<DialSlot>| match s.rx.borrow().as_ref() {
            Some(Err(f)) => Some(ConnectError(Box::new(f.clone())).into()),
            _ if s.timed_out.load(Ordering::Acquire) => Some(self.timeout_err()),
            _ => None,
        };
        r.iter().rev().filter(|s| s.runtime == rt).find_map(err)
    }

    fn usable(live: Option<&Connection>) -> Option<Connection> {
        let mut c = live.filter(|c| connection::usable_on_current(c))?.clone();
        (!is_dead(&mut c)).then_some(c)
    }
}

/// The write and the head are polled together so a peer that answers before reading the whole
/// request is heard.
async fn exchange(
    response: client::ResponseFuture,
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    end: Arc<End>,
    confirm: Option<(Weak<Shared>, u64)>,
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
    let confirm = confirm.filter(|&(_, g)| {
        end.confirm_gen.load(Ordering::Acquire) == g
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
                    if let Some((w, g)) = this.confirm.take() {
                        if let Some(shared) = w.upgrade() {
                            shared.notify(Some(&this.end), TransportState::Connected, g);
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
