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
    fmt,
    future::{poll_fn, Future},
    mem,
    pin::{pin, Pin},
    sync::{
        atomic::{fence, AtomicU64, Ordering},
        Arc, Mutex, PoisonError, Weak,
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
    EngineDial, GrpcPolicyRefusal, GrpcSendPolicy, KvChannelPrep, TransportState,
    TransportStateHook,
};
#[cfg(feature = "test-util")]
use tokio::io::{AsyncRead, AsyncWrite};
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
use tracing::{debug, info, warn};

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout, TlsDial, ALPN_H2};
use crate::RequestDeadline;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

static GRPC_STATUS: HeaderName = HeaderName::from_static("grpc-status");
const RESYNC_EVENTS: u8 = 1;
const RESYNC_PREPARE: u8 = 2;
const MAX_DRAINING_SIBLINGS: usize = 8;

tokio::task_local! {
    static PROBE_END: Mutex<Option<Arc<End>>>;
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SiblingMode {
    #[default]
    Unverified,
    Verified,
    Shared,
}
#[derive(Default, PartialEq, Eq)]
enum PeerId {
    #[default]
    Unprobed,
    Missing,
    Known(HeaderValue),
}
#[derive(Default)]
struct PeerState {
    addr: Option<std::net::SocketAddr>,
    id: PeerId,
    /// Bitmask of [`RESYNC_EVENTS`] / [`RESYNC_PREPARE`] callers that still owe a one-shot
    /// `OutOfRange` resync after the peer moved or its instance id changed; loads-only never consumes.
    moved: u8,
    mode: SiblingMode,
    gen: u64,
    sibling: Option<Arc<Shared>>,
    /// Verified sibling ends still draining after GOAWAY for the current primary generation.
    draining: Vec<Arc<End>>,
}

impl PeerState {
    fn retain_draining(&mut self, old: Arc<End>) -> Option<Arc<End>> {
        if old.closed.load(Ordering::Acquire) {
            return None;
        }
        self.draining.retain(|e| !e.closed.load(Ordering::Acquire));
        let evicted =
            (self.draining.len() >= MAX_DRAINING_SIBLINGS).then(|| self.draining.remove(0));
        self.draining.push(old);
        evicted
    }
}
/// Response metadata header carrying a server's per-instance identifier for sibling affinity.
pub const INSTANCE_ID_METADATA_KEY: &str = "smg-instance-id";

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
    confirm: Option<Weak<Shared>>,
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
        let confirm = (self.shared.transport_hook.is_some()
            && !path.ends_with("/SubscribeKvEvents")
            && !path.ends_with("/HealthCheck")
            && !path.starts_with("/grpc.health.v1.Health/")
            && !path.ends_with("/GetLoads")
            && !path.ends_with("/Generate"))
        .then(|| Arc::downgrade(&self.shared));
        let probe = path == "/grpc.health.v1.Health/Check";
        let request = Request::from_parts(parts, ());
        let ended = body.is_end_stream();
        let shared = Arc::clone(&self.shared);
        let policy = self.policy.clone();
        Box::pin(async move {
            let mut connection = shared.ready(probe).await?;
            if shared.primary.is_none() || probe {
                let _ = PROBE_END.try_with(|slot| {
                    *slot.lock().unwrap_or_else(PoisonError::into_inner) =
                        Some(Arc::clone(&connection.end));
                });
            }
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

#[derive(Default)]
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
    notify_lock: Mutex<()>,
    sibling_gen: u64,
    primary: Option<Weak<Shared>>,
    peer_state: Mutex<PeerState>,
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
            notify_lock: Mutex::new(()),
            custom_dial: Some(custom_dial),
            ..Default::default()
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

    /// Runs `f` on this primary channel and returns `None` if it ran on a superseded or closed
    /// transport connection.
    pub async fn same_primary_transport<F, Fut, T, E>(&self, f: F) -> Option<Result<T, E>>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        let (out, used) = PROBE_END
            .scope(Mutex::new(None), async {
                let out = f().await;
                let used =
                    PROBE_END.with(|s| s.lock().unwrap_or_else(PoisonError::into_inner).take());
                (out, used)
            })
            .await;
        let live = self.shared.live();
        let stale = match (used, live) {
            (Some(u), Some(l)) => {
                !Arc::ptr_eq(&u, &l.end) || (out.is_ok() && u.closed.load(Ordering::Acquire))
            }
            (Some(u), None) => out.is_ok() && u.closed.load(Ordering::Acquire),
            (None, Some(l)) => out.is_err() && !l.end.closed.load(Ordering::Acquire),
            (None, None) => false,
        };
        (!stale).then_some(out)
    }

    pub(crate) fn peer(&self) -> String {
        peer_of(&self.shared.origin)
    }
    async fn probe_id(&self) -> (Result<Option<HeaderValue>, tonic::Status>, Option<Arc<End>>) {
        const MAX_PROBE_BODY_BYTES: usize = 64 * 1024;
        let b = tonic::body::Body::new(http_body_util::Full::new(Bytes::from_static(&[0; 5])));
        let req = match Request::post("/grpc.health.v1.Health/Check")
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .body(b)
        {
            Ok(req) => req,
            Err(e) => return (Err(tonic::Status::from_error(e.into())), None),
        };
        PROBE_END
            .scope(Mutex::new(None), async {
                let res = tokio::time::timeout(self.shared.connect_timeout, async {
                    let resp = self
                        .clone()
                        .call(req)
                        .await
                        .map_err(tonic::Status::from_error)?;
                    if resp.status() == StatusCode::NOT_FOUND {
                        return Ok(None);
                    }
                    if resp.status() != StatusCode::OK {
                        return Err(http_probe_status(resp.status()));
                    }
                    let id = resp
                        .headers()
                        .get(INSTANCE_ID_METADATA_KEY)
                        .filter(|v| !v.is_empty())
                        .cloned();
                    let code = if let Some(v) = resp.headers().get(&GRPC_STATUS) {
                        Some(Code::from_bytes(v.as_bytes()))
                    } else if resp.body().is_end_stream() {
                        None
                    } else {
                        let mut body = resp.into_body();
                        let mut code = None;
                        let mut data_bytes = 0usize;
                        while let Some(frame) =
                            poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await
                        {
                            let frame = frame.map_err(tonic::Status::from_error)?;
                            if let Some(data) = frame.data_ref() {
                                data_bytes = data_bytes.saturating_add(data.len());
                                if data_bytes > MAX_PROBE_BODY_BYTES {
                                    return Err(tonic::Status::internal(
                                        "identity probe response body too large",
                                    ));
                                }
                            } else if let Some(trailers) = frame.trailers_ref() {
                                if let Some(v) = trailers.get(&GRPC_STATUS) {
                                    code = Some(Code::from_bytes(v.as_bytes()));
                                }
                            }
                        }
                        code
                    };
                    match code {
                        Some(Code::Ok) => Ok(id),
                        Some(Code::Unimplemented | Code::NotFound) => Ok(None),
                        Some(c) => Err(grpc_probe_status(c)),
                        None => Err(tonic::Status::unknown("identity probe missing grpc-status")),
                    }
                })
                .await
                .unwrap_or_else(|_| {
                    Err(tonic::Status::deadline_exceeded("identity probe timed out"))
                });
                let used =
                    PROBE_END.with(|s| s.lock().unwrap_or_else(PoisonError::into_inner).take());
                (res, used)
            })
            .await
    }
    /// Probes `smg-instance-id` -> `Verified`/`Shared` until the primary redials or its instance
    /// id changes; transient sibling probe errors fall back to primary while keeping `Unverified`
    /// retryable. `prep` binds a caller's preparation verdict and probed primary generation;
    /// `moved` emits one-shot `OutOfRange` per caller bit (`RESYNC_PREPARE` / `RESYNC_EVENTS`).
    pub(crate) async fn kv_channel(
        &self,
        ev_sub: Option<bool>,
        prep: Option<KvChannelPrep>,
    ) -> Result<(Self, u64), tonic::Status> {
        use SiblingMode::{Shared as ModeShared, Verified};
        let (s, policy) = (&self.shared, self.policy.clone());
        #[cfg(feature = "test-util")]
        if s.custom_dial.is_some() {
            return Ok((self.clone(), 0));
        }
        let p = s.ready(false).await.map_err(tonic::Status::from_error)?;
        let bit = match ev_sub {
            None => RESYNC_PREPARE,
            Some(true) => RESYNC_EVENTS,
            Some(false) => 0,
        };
        let (sib, mut gen, mode) = {
            let g = s.peer();
            if !s.is_same_live(&p.end) {
                return Err(tonic::Status::unavailable(
                    "KV primary changed; re-verifying",
                ));
            }
            (g.sibling.clone(), g.gen, g.mode)
        };
        let (mut shared, mut ok) = (Arc::clone(s), true);
        let peer = p.end.peer_addr.get().copied();
        let sib_live = |x: &Shared| Shared::sib_live_conn(x, peer).is_some();
        let prep_same_gen = prep.is_some_and(|pr| pr.primary_gen() != 0 && pr.primary_gen() == gen);
        let want_shared = prep.is_some_and(|pr| !pr.use_sibling());
        let want_sib = prep.is_some_and(KvChannelPrep::use_sibling);
        if let (Verified, true, Some(sib)) = (
            mode,
            !want_shared && (!want_sib || prep_same_gen) && s.is_same_live(&p.end),
            sib.filter(|x| sib_live(x)),
        ) {
            shared = sib;
        } else if want_sib && (prep.is_some_and(KvChannelPrep::is_isolated) || prep_same_gen) {
            // Hooked callers fail closed below (`lost`); hook-less callers on the same probed
            // primary generation fall back without repeating the primary identity probe.
        } else if want_shared && (prep_same_gen || mode == ModeShared || mode == Verified) {
            // Primary generation was already probed during prepare or mode transition.
        } else if mode != ModeShared {
            if s.take_moved(bit) {
                return Err(tonic::Status::out_of_range("KV peer changed"));
            }
            let _probe_guard = p.end.probe_lock.lock().await;
            let skip_probe = {
                let mut g = s.peer();
                if g.moved & bit != 0 {
                    g.moved &= !bit;
                    return Err(tonic::Status::out_of_range("KV peer changed"));
                }
                if !s.is_same_live(&p.end) || g.gen != gen {
                    return Err(tonic::Status::unavailable(
                        "KV primary changed; re-verifying",
                    ));
                }
                if let (Verified, true, Some(sib)) = (
                    g.mode,
                    !want_shared && (!want_sib || prep_same_gen),
                    g.sibling.clone().filter(|x| sib_live(x)),
                ) {
                    shared = sib;
                    true
                } else {
                    g.mode == ModeShared || (want_shared && (prep_same_gen || g.mode == Verified))
                }
            };
            if !skip_probe {
                let (id_res, prim_end) = self.probe_id().await;
                let id_p = id_res?;
                ok = s.is_same_live(&p.end)
                    && prim_end.as_ref().is_some_and(|e| Arc::ptr_eq(e, &p.end));
                if ok {
                    let pid = id_p.clone().map_or(PeerId::Missing, PeerId::Known);
                    if let Some(next_gen) = s.note_peer(peer, pid, gen) {
                        gen = next_gen;
                    } else {
                        ok = false;
                    }
                }
                drop(_probe_guard);
                if s.take_moved(bit) {
                    return Err(tonic::Status::out_of_range("KV peer changed"));
                }
                if ok && !want_shared {
                    if let Some(verified) = self.verify_sibling(&p.end, gen, peer, id_p).await {
                        shared = verified;
                    }
                }
            }
        }
        let is_sib = !Arc::ptr_eq(&shared, s);
        let mut g = s.peer();
        if g.moved & bit != 0 {
            g.moved &= !bit;
            return Err(tonic::Status::out_of_range("KV peer changed"));
        }
        let still = ok && s.is_same_live(&p.end) && g.gen == gen;
        let lost = prep.is_some_and(KvChannelPrep::is_isolated) && !is_sib;
        if !still {
            return Err(tonic::Status::unavailable(
                "KV primary changed; re-verifying",
            ));
        }
        if lost {
            return Err(tonic::Status::unavailable("KV sibling lost; re-preparing"));
        }
        Ok((Self { shared, policy }, gen))
    }
    async fn verify_sibling(
        &self,
        end: &Arc<End>,
        gen: u64,
        peer: Option<std::net::SocketAddr>,
        id_p: Option<HeaderValue>,
    ) -> Option<Arc<Shared>> {
        use SiblingMode::{Shared as ModeShared, Unverified, Verified};
        let s = &self.shared;
        let sib_live = |x: &Shared| Shared::sib_live_conn(x, peer).is_some();
        let Some(id) = id_p else {
            let abort = {
                let mut g = s.peer();
                let keep = g.mode == Verified && g.sibling.as_deref().is_some_and(sib_live);
                if s.is_same_live(end) && g.gen == gen && !keep {
                    g.mode = ModeShared;
                    g.sibling.take()
                } else {
                    None
                }
            };
            if let Some(dead) = abort {
                dead.abort_stale_live();
            }
            return None;
        };
        let (cur, evicted) = {
            let mut g = s.peer();
            if !s.is_same_live(end) || g.gen != gen || g.mode == ModeShared {
                return None;
            }
            let mut evicted = None;
            if g.mode == Verified {
                if let Some(verified) = g.sibling.as_ref().filter(|x| sib_live(x)) {
                    return Some(Arc::clone(verified));
                }
                g.mode = Unverified;
                if let Some(old) = g.sibling.as_deref().and_then(Shared::take_live) {
                    evicted = g.retain_draining(old.end);
                }
            }
            (
                Arc::clone(g.sibling.get_or_insert_with(|| s.new_sibling(gen))),
                evicted,
            )
        };
        if let Some(end) = evicted {
            end.abort_driver();
        }
        let mut sc = self.clone();
        sc.shared = Arc::clone(&cur);
        let (probed, sib_end) = sc.probe_id().await;
        s.finish_sibling_probe(end, gen, peer, &cur, &id, sib_end.as_ref(), probed)
    }
    pub(crate) async fn prepare_sibling(&self) -> Result<KvChannelPrep, tonic::Status> {
        let (ch, gen) = self.kv_channel(None, None).await?;
        let use_sibling = !Arc::ptr_eq(&self.shared, &ch.shared);
        let isolated = self.shared.transport_hook.is_some() && use_sibling;
        Ok(KvChannelPrep::for_transport(isolated, use_sibling, gen))
    }
}

fn http_probe_status(status: StatusCode) -> tonic::Status {
    let code = match status.as_u16() {
        400 => Code::Internal,
        401 => Code::Unauthenticated,
        403 => Code::PermissionDenied,
        404 => Code::Unimplemented,
        429 | 502 | 503 | 504 => Code::Unavailable,
        _ => Code::Unknown,
    };
    tonic::Status::new(code, format!("identity probe HTTP {}", status.as_u16()))
}

fn grpc_probe_status(code: Code) -> tonic::Status {
    let code = if code == Code::OutOfRange {
        Code::Unavailable
    } else {
        code
    };
    tonic::Status::new(code, format!("identity probe gRPC status {code:?}"))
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
            notify_lock: Mutex::new(()),
            #[cfg(feature = "test-util")]
            custom_dial: None,
            ..Default::default()
        }))
    }
    fn new_sibling(self: &Arc<Self>, gen: u64) -> Arc<Self> {
        Arc::new(Self {
            origin: self.origin.clone(),
            authorization: self.authorization.clone(),
            connect_timeout: self.connect_timeout,
            tls: self.tls.clone(),
            primary: Some(Arc::downgrade(self)),
            sibling_gen: gen,
            ..Default::default()
        })
    }
    #[cfg(test)]
    fn sibling(self: &Arc<Self>) -> Arc<Self> {
        let mut g = self.peer();
        let gen = g.gen;
        Arc::clone(g.sibling.get_or_insert_with(|| self.new_sibling(gen)))
    }
    fn is_same_live(&self, end: &Arc<End>) -> bool {
        self.live()
            .is_some_and(|c| Arc::ptr_eq(&c.end, end) && !c.end.closed.load(Ordering::Acquire))
    }
    fn is_conn_ready(c: &Connection) -> bool {
        !c.end.closed.load(Ordering::Acquire) && {
            let mut reqs = c.requests.clone();
            let mut cx = Context::from_waker(Waker::noop());
            !matches!(reqs.poll_ready(&mut cx), Poll::Ready(Err(_)))
        }
    }
    fn sib_live_conn(cur: &Self, peer: Option<std::net::SocketAddr>) -> Option<Connection> {
        let p = peer?;
        let c = cur.live()?;
        (c.end.peer_addr.get().copied() == Some(p) && Self::is_conn_ready(&c)).then_some(c)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "binds probe result to exact primary end, gen, peer, sibling shared, id, and sibling end"
    )]
    fn finish_sibling_probe(
        &self,
        end: &Arc<End>,
        gen: u64,
        peer: Option<std::net::SocketAddr>,
        cur: &Arc<Self>,
        id: &HeaderValue,
        sib_end: Option<&Arc<End>>,
        probed: Result<Option<HeaderValue>, tonic::Status>,
    ) -> Option<Arc<Self>> {
        use SiblingMode::{Shared as ModeShared, Unverified, Verified};
        let (chosen, abort, transient_err) = {
            let mut g = self.peer();
            let same_gen = self.is_same_live(end) && g.gen == gen;
            let same_sib = same_gen && g.sibling.as_ref().is_some_and(|x| Arc::ptr_eq(x, cur));
            let cur_live = same_sib.then(|| cur.live()).flatten();
            let same_end = matches!(
                (sib_end, &cur_live),
                (Some(se), Some(c)) if Arc::ptr_eq(&c.end, se)
            );
            match (same_gen, same_sib, g.mode, probed) {
                (true, true, Unverified, Ok(Some(sid))) if sid == *id => {
                    if let (true, Some(c)) = (same_end, &cur_live) {
                        if peer.is_some()
                            && c.end.peer_addr.get().copied() == peer
                            && Self::is_conn_ready(c)
                        {
                            g.mode = Verified;
                            (Some(Arc::clone(cur)), None, None)
                        } else {
                            (
                                None,
                                g.sibling.take(),
                                Some("sibling closed after probe".to_owned()),
                            )
                        }
                    } else {
                        (None, None, None)
                    }
                }
                (true, true, Unverified, Ok(_)) => {
                    if same_end {
                        g.mode = ModeShared;
                        (None, g.sibling.take(), None)
                    } else {
                        (None, None, None)
                    }
                }
                (true, true, Unverified, Err(e)) => {
                    let superseded = match (sib_end, &cur_live) {
                        (Some(_), _) => !same_end,
                        (None, Some(c)) => Self::is_conn_ready(c),
                        (None, None) => false,
                    };
                    if superseded {
                        (None, None, None)
                    } else {
                        (None, g.sibling.take(), Some(e.to_string()))
                    }
                }
                (true, _, Verified, _) => (
                    g.sibling
                        .as_ref()
                        .filter(|x| Self::sib_live_conn(x, peer).is_some())
                        .cloned(),
                    None,
                    None,
                ),
                _ => (None, None, None),
            }
        };
        if let Some(reason) = transient_err {
            warn!(
                "KV sibling identity probe to {} failed ({reason}); falling back to shared primary channel",
                peer_of(&self.origin)
            );
        }
        if let Some(dead) = abort {
            dead.abort_stale_live();
        }
        chosen
    }
    fn peer(&self) -> std::sync::MutexGuard<'_, PeerState> {
        self.peer_state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn note_peer(
        &self,
        peer: Option<std::net::SocketAddr>,
        id: PeerId,
        expected_gen: u64,
    ) -> Option<u64> {
        let (next_gen, sib, draining) = {
            let mut g = self.peer();
            if g.gen != expected_gen {
                return None;
            }
            let (sib, draining) = Self::note_peer_locked(&mut g, peer, Some(id));
            (g.gen, sib, draining)
        };
        if let Some(sib) = sib {
            sib.abort_stale_live();
        }
        for end in draining {
            end.abort_driver();
        }
        Some(next_gen)
    }
    fn note_peer_locked(
        g: &mut PeerState,
        peer: Option<std::net::SocketAddr>,
        id: Option<PeerId>,
    ) -> (Option<Arc<Shared>>, Vec<Arc<End>>) {
        let moved = g.addr.is_some() && peer.is_some() && g.addr != peer;
        let diff = matches!(&id, Some(n) if g.id != PeerId::Unprobed && g.id != *n);
        g.addr = if moved { peer } else { g.addr.or(peer) };
        if moved || diff {
            g.moved |= RESYNC_EVENTS | RESYNC_PREPARE;
        }
        if let Some(new) = id {
            g.id = new;
            if !moved && !diff {
                return (None, Vec::new());
            }
        } else if moved {
            g.id = PeerId::Unprobed;
        }
        g.mode = SiblingMode::Unverified;
        g.gen += 1;
        (g.sibling.take(), mem::take(&mut g.draining))
    }
    fn take_moved(&self, bit: u8) -> bool {
        let mut g = self.peer();
        let hit = g.moved & bit != 0;
        g.moved &= !bit;
        hit
    }
    fn live_peer(&self) -> Option<std::net::SocketAddr> {
        let c = self.live()?;
        (!c.end.closed.load(Ordering::Acquire)).then(|| c.end.peer_addr.get().copied())?
    }
    fn primary_live_peer(self: &Arc<Self>) -> Option<std::net::SocketAddr> {
        let p = self.primary.as_ref()?.upgrade()?;
        let ok = {
            let g = p.peer();
            g.mode == SiblingMode::Unverified
                && g.gen == self.sibling_gen
                && g.sibling.as_ref().is_some_and(|x| Arc::ptr_eq(x, self))
        };
        ok.then(|| p.live_peer())?
    }
    fn take_live(&self) -> Option<Connection> {
        debug_assert!(self.transport_hook.is_none(), "hooked channel draining");
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
    fn abort_stale_live(&self) {
        debug_assert!(self.transport_hook.is_none(), "hooked channel aborted");
        let c = { self.live.lock().unwrap_or_else(|e| e.into_inner()).take() };
        c.inspect(|c| c.end.abort_driver());
    }

    fn notify(&self, end: Option<&Arc<End>>, state: TransportState) {
        if let Some(hook) = &self.transport_hook {
            let _g = self.notify_lock.lock();
            match end {
                Some(e) if self.live().is_some_and(|l| Arc::ptr_eq(&l.end, e)) => match state {
                    TransportState::Failed if !e.failed_reported.swap(true, Ordering::AcqRel) => {}
                    TransportState::Connected
                        if !e.closed.load(Ordering::Acquire)
                            && !e.failed_reported.load(Ordering::Acquire)
                            && !e.confirmed.swap(true, Ordering::AcqRel) => {}
                    _ => return,
                },
                Some(_) => return,
                None => {
                    if let (TransportState::Failed, Some(l)) = (state, self.live()) {
                        l.end.confirmed.store(true, Ordering::Release);
                    }
                }
            }
            hook(state);
        }
    }

    fn live(&self) -> Option<Connection> {
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one a dial under the
    /// call gives.
    async fn ready(self: &Arc<Self>, probe: bool) -> Result<Connection, BoxError> {
        let sib = self.primary.is_some() && !probe;
        let live = if sib {
            let p = self.primary.as_ref().and_then(Weak::upgrade);
            let ok = p.and_then(|p| {
                let g = p.peer();
                (g.mode == SiblingMode::Verified
                    && g.gen == self.sibling_gen
                    && g.sibling.as_ref().is_some_and(|x| Arc::ptr_eq(x, self)))
                .then(|| self.live())
                .flatten()
            });
            match ok {
                Some(live) => Some(live),
                None => return Err(tonic::Status::unavailable("KV sibling invalidated").into()),
            }
        } else {
            self.live()
        };
        if let Some(mut live) = live {
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
                return Ok(live);
            }
        }
        if sib {
            return Err(tonic::Status::unavailable("KV sibling invalidated").into());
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
        let (o, tls, is_sib) = (&self.origin, self.tls.as_ref(), self.primary.is_some());
        let get_pin = || self.primary_live_peer().ok_or("primary down");
        let pin = is_sib.then(get_pin).transpose()?;
        #[cfg(feature = "test-util")]
        let dialled = if let Some(custom_dial) = &self.custom_dial {
            custom_dial(dial_deadline, owner).await
        } else {
            connection::connect(o, dial_deadline, tls, pin, owner).await
        };
        #[cfg(not(feature = "test-util"))]
        let dialled = connection::connect(o, dial_deadline, tls, pin, owner).await;
        let connection = dialled.inspect_err(|_| self.notify(None, TransportState::Failed))?;
        let previous = if is_sib {
            let peer = connection.end.peer_addr.get().copied();
            let mut prev = None;
            let ok = peer.is_some()
                && self
                    .primary
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .is_some_and(|p| {
                        let g = p.peer();
                        let allow = g.mode == SiblingMode::Unverified
                            && g.gen == self.sibling_gen
                            && g.sibling.as_ref().is_some_and(|x| Arc::ptr_eq(x, self))
                            && p.live_peer() == peer;
                        if allow {
                            prev = self
                                .live
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .replace(connection.clone());
                        }
                        allow
                    });
            if !ok {
                connection.end.abort_driver();
                return Err("primary peer changed".into());
            }
            if let Some(prev) = &prev {
                prev.end.abort_driver();
            }
            prev
        } else {
            let (prev, old_sib, old_draining) = {
                let mut g = self.peer();
                let prev = self
                    .live
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .replace(connection.clone());
                let (old_sib, old_draining) =
                    Self::note_peer_locked(&mut g, connection.end.peer_addr.get().copied(), None);
                (prev, old_sib, old_draining)
            };
            if let Some(sib) = old_sib {
                sib.abort_stale_live();
            }
            for end in old_draining {
                end.abort_driver();
            }
            prev
        };
        fence(Ordering::SeqCst);
        if connection.end.closed.load(Ordering::Acquire) {
            self.notify(Some(&connection.end), TransportState::Failed);
        }
        if previous.is_some() || (is_sib && self.dials.load(Ordering::Acquire) > 0) {
            let role = if is_sib { "kv events" } else { "primary" };
            info!(
                "re-dialled {} ({role}) after its connection ended",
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
    confirm: Option<Weak<Shared>>,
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
    let confirm = confirm.filter(|_| {
        !end.confirmed.load(Ordering::Acquire)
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
                    if let Some(shared) = this.confirm.take().and_then(|w| w.upgrade()) {
                        shared.notify(Some(&this.end), TransportState::Connected);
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
