//! The engine clients' HTTP/2 channel: one primary connection per engine
//! (plus a lazy KV-event sibling on IP endpoints), run over h2 from the caller.
//!
//! Each gRPC client of this crate (`vllm_engine`, `sglang_scheduler`,
//! `tokenspeed_scheduler`, `trtllm_service`, `mlx_engine`, and the EPD
//! encode client `tokenspeed_encoder`) connects to its backend the same
//! way: accept `http://`/`grpc://` (or TLS `https://`/`grpcs://`), convert the
//! gRPC scheme to its HTTP equivalent, dial under a connect timeout, and
//! run every call over a [`Channel`] with the same keep-alive profile (and a
//! 4 MiB stream window on the KV-event sibling). This module centralises that
//! pipeline so adding a new engine, or tuning the transport profile, touches
//! one place instead of one per client.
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
    io::{self, ErrorKind},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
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
use smg_worker::worker::{EngineDial, GrpcPolicyRefusal, GrpcSendPolicy};
use tokio::{
    sync::watch,
    time::{timeout, timeout_at, Instant},
};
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
    metadata::MetadataValue,
    Code, ConnectError,
};
use tracing::{debug, info};

use self::connection::{Connection, DialFailure, End, KeepAliveTimeout, TlsDial, ALPN_H2};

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
    kv: (Option<KvGuard>, bool),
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
        let probe = parts.extensions.remove::<ProbeCall>();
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
            if let Some(p) = &probe {
                let _ = p.end.set(Arc::clone(&connection.end));
            }
            let kv = shared.kv.primary.clone().map(|p| {
                shared.kv.active_streams.fetch_add(1, Ordering::AcqRel);
                KvGuard(Arc::clone(&shared.kv.active_streams), p)
            });
            let gate = probe.map(|p| (connection.requests, p));
            exchange(response, stream, body, connection.end, ended, kv, gate).await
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
    fields.remove(KV_HDR);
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

/// Grace beyond `connect_timeout` so a live dial delivers its own error before waiters evict it.
const DIAL_SLOT_GRACE: Duration = Duration::from_millis(50);

/// Cap on sibling subscribe setup, leaving headroom inside the worker's 500 ms contact grace.
const SIBLING_FALLBACK_WAIT: Duration = Duration::from_millis(200);

const KV_HDR: &str = "x-smg-kv-channel";
const KV_FAILOVER: &str = "failover";
const KV_RETIRED: &str = "retired";

type DialOutcome = Result<Connection, (ErrorKind, DialFailure)>;

#[derive(Default)]
struct ProbeState {
    end: OnceLock<Arc<End>>,
    sent: OnceLock<(u64, Instant)>,
}

type ProbeCall = Arc<ProbeState>;

#[derive(Default)]
struct KvState {
    /// Primary only: lazy KV-event sibling channel for IP-literal endpoints.
    sibling: OnceLock<Arc<Shared>>,
    /// Sibling only: back-reference to the primary channel (`Some` marks this `Shared` as sibling).
    primary: Option<Weak<Shared>>,
    /// Primary only: keep routing subscribes directly to primary until a primary subscribe succeeds.
    prefer_primary: AtomicBool,
    /// Primary only: previous probe retired primary; a second consecutive retirement sets `prefer_primary`.
    retired_probe: AtomicBool,
    /// Sibling only: open KV streams on this sibling; gates primary probe bounding.
    active_streams: Arc<AtomicUsize>,
}

struct DialSlot {
    id: u64,
    deadline: Instant,
    rx: watch::Receiver<Option<DialOutcome>>,
    task: tokio::task::JoinHandle<()>,
    runtime: tokio::runtime::Id,
}

fn unpoison<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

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
    kv: KvState,
    /// The connection the clones share: the latest dial's, `None` before
    /// the first.
    live: Mutex<Option<Connection>>,
    /// Sync slot for the single-flight dial task; never held across `.await`, so a parked
    /// runtime cannot block callers on another runtime.
    dial: Mutex<Option<Arc<DialSlot>>>,
    /// Dial slot ids, incremented on each spawn. A finishing dial task publishes to `live` only
    /// while the `dial` slot still holds its id, so an evicted or replaced dial never overwrites
    /// `live`.
    dials: AtomicU64,
    #[cfg(test)]
    dial_gate: Arc<tokio::sync::Mutex<()>>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(slot) = unpoison(&self.dial).take() {
            slot.task.abort();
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
        let shared = Shared::unconnected_tls(endpoint, connect_timeout, key, tls)?;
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

    #[cfg(test)]
    pub(crate) fn kv_event_sibling(&self) -> Self {
        let shared = self
            .shared
            .sibling_or_primary(false)
            .0
            .map_or_else(|| Arc::clone(&self.shared), |(s, _)| s);
        let policy = self.policy.clone();
        Self { shared, policy }
    }

    /// Runs `attempt` on the KV-event sibling, then once on the primary if the sibling's transport
    /// fails (dial, h2, keep-alive) or gives no response head within `SIBLING_FALLBACK_WAIT` (which
    /// spans the sibling's dial). Engine statuses and policy refusals pass through as is; post-head
    /// sibling errors preserve their status while marking failover so the next subscribe runs on
    /// primary.
    pub(crate) async fn subscribe_kv<F: Future<Output = Result<T, tonic::Status>>, T>(
        &self,
        mut attempt: impl FnMut(Self) -> F,
    ) -> Result<T, tonic::Status> {
        let (sib, forced) = self.shared.sibling_or_primary(false);
        if let Some((shared, wait)) = sib {
            let policy = self.policy.clone();
            let reason = match timeout(wait, attempt(Self { shared, policy })).await {
                Ok(Err(s)) if is_conn_err(&s, false) => s.to_string(),
                Ok(r) => return r,
                Err(elapsed) => elapsed.to_string(),
            };
            info!("KV-event sibling to {} failed: {reason}", self.peer());
        }
        let res = attempt(self.clone()).await;
        let _ = (forced && res.is_ok()).then(|| self.shared.sibling_or_primary(true));
        res
    }

    pub(crate) fn shared(&self) -> &Shared {
        &self.shared
    }
}

fn is_conn_err(s: &tonic::Status, skip_graceful: bool) -> bool {
    let ok = |h: &h2::Error| !(skip_graceful && End::remote_graceful(h));
    policy_refusal(s).is_none()
        && sources(s).any(|e| {
            e.is::<ConnectError>() || e.is::<KeepAliveTimeout>() || e.downcast_ref().is_some_and(ok)
        })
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
        Self::unconnected_tls(endpoint, connect_timeout, key, None)
    }

    fn unconnected_tls(
        endpoint: &str,
        connect_timeout: Duration,
        key: Option<&str>,
        tls: Option<GrpcTlsConfig>,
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
            kv: KvState::default(),
            live: Mutex::new(None),
            dial: Mutex::default(),
            dials: AtomicU64::new(0),
            #[cfg(test)]
            dial_gate: Arc::default(),
        }))
    }

    fn live(&self) -> Option<Connection> {
        unpoison(&self.live).clone()
    }

    /// The shared connection, ready to take a stream: the live one once it
    /// has room for a stream (h2 queues the call behind the peer's
    /// concurrency limit here, no error), else the one the single-flight dial
    /// task gives; that task outlives a caller that gives up.
    async fn ready(self: &Arc<Self>) -> Result<Connection, BoxError> {
        if let Some(mut live) = self.live() {
            if poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
                return Ok(live);
            }
        }
        let mut connection = self.connected().await?;
        while let Err(e) = poll_fn(|cx| connection.requests.poll_ready(cx)).await {
            match self.live() {
                Some(newer) if !Arc::ptr_eq(&newer.end, &connection.end) => connection = newer,
                _ => return Err(connection.end.failure(e)),
            }
        }
        Ok(connection)
    }

    async fn connected(self: &Arc<Self>) -> Result<Connection, BoxError> {
        let mut retried = false;
        let rt = tokio::runtime::Handle::current().id();
        loop {
            let slot = {
                let mut st = unpoison(&self.dial);
                if let Some(live) = self.live_ready() {
                    return Ok(live);
                }
                let gone =
                    |c: &mut Arc<DialSlot>| c.task.is_finished() || Instant::now() >= c.deadline;
                if let Some(old) = st.take_if(gone) {
                    old.task.abort();
                }
                Arc::clone(st.get_or_insert_with(|| Arc::new(self.spawn_dial(rt))))
            };
            let mut rx = slot.rx.clone();
            let _ = timeout_at(slot.deadline, rx.wait_for(Option::is_some)).await;
            if let Some(res) = rx.borrow().clone().or_else(|| self.live_ready().map(Ok)) {
                return res.map_err(|(k, f)| ConnectError(io::Error::new(k, f).into()).into());
            }
            let mut st = unpoison(&self.dial);
            if let Some(old) = st.take_if(|c| c.id == slot.id) {
                old.task.abort();
            }
            if (Instant::now() >= slot.deadline && slot.runtime == rt)
                || std::mem::replace(&mut retried, true)
            {
                let err = DialFailure::timed_out(&peer_of(&self.origin), self.connect_timeout);
                return Err(ConnectError(err.into()).into());
            }
        }
    }

    #[expect(clippy::disallowed_methods, reason = "bounded dial; aborted on drop")]
    fn spawn_dial(self: &Arc<Self>, runtime: tokio::runtime::Id) -> DialSlot {
        let id = self.dials.fetch_add(1, Ordering::AcqRel) + 1;
        let dl = crate::RequestDeadline::after(self.connect_timeout);
        let deadline = dl.at() + self.connect_timeout.min(DIAL_SLOT_GRACE);
        let (tx, rx) = watch::channel(None);
        let weak = Arc::downgrade(self);
        let origin = self.origin.clone();
        let tls = self.tls.clone();
        let kv = self.kv.primary.is_some();
        #[cfg(test)]
        let gate = Arc::clone(&self.dial_gate);
        let task = tokio::spawn(async move {
            #[cfg(test)]
            drop(gate.lock().await);
            let res = connection::connect(&origin, dl, tls.as_ref(), kv).await;
            let Some(shared) = weak.upgrade() else {
                return;
            };
            let mut st = unpoison(&shared.dial);
            if st.take_if(|c| c.id == id).is_some() {
                if let Ok(conn) = &res {
                    if unpoison(&shared.live).replace(conn.clone()).is_some() {
                        info!("re-dialled {} after its connection ended", peer_of(&origin));
                    }
                }
                let _ = tx.send(Some(res.map_err(|e| {
                    let kind = e.downcast_ref().map_or(ErrorKind::Other, io::Error::kind);
                    (kind, DialFailure::replay_of(&*e))
                })));
            }
        });
        DialSlot {
            id,
            deadline,
            rx,
            task,
            runtime,
        }
    }

    /// Dials the origin and publishes the connection to the clones.
    async fn dial(&self) -> Result<Connection, BoxError> {
        let dl = crate::RequestDeadline::after(self.connect_timeout);
        let connection = connection::connect(&self.origin, dl, self.tls.as_ref(), false).await?;
        let previous = unpoison(&self.live).replace(connection.clone());
        if previous.is_some() {
            info!(
                "re-dialled {} after its connection ended",
                peer_of(&self.origin)
            );
        }
        Ok(connection)
    }

    fn live_ready(&self) -> Option<Connection> {
        let mut cx = Context::from_waker(Waker::noop());
        let mut conn = self.live()?;
        (!matches!(conn.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))).then_some(conn)
    }

    /// Lazy KV-event sibling for direct IP endpoints; hostnames retain primary for pod affinity.
    fn sibling_or_primary(self: &Arc<Self>, clear: bool) -> (Option<(Arc<Self>, Duration)>, bool) {
        let f = self.kv.prefer_primary.fetch_and(!clear, Ordering::AcqRel);
        let h = self.origin.host().unwrap_or_default();
        let ip = h.trim_matches(['[', ']']).parse::<std::net::IpAddr>();
        if clear || f || self.kv.primary.is_some() || ip.is_err() {
            return (None, f);
        }
        let sib = Arc::clone(self.kv.sibling.get_or_init(|| {
            let mut sh = Shared::default();
            (sh.origin, sh.connect_timeout) = (self.origin.clone(), self.connect_timeout);
            (sh.authorization, sh.tls) = (self.authorization.clone(), self.tls.clone());
            sh.kv.primary = Some(Arc::downgrade(self));
            Arc::new(sh)
        }));
        let w = self.connect_timeout.min(SIBLING_FALLBACK_WAIT);
        (Some((sib, w)), false)
    }

    /// Bounds a unary primary probe while a KV sibling stream is active, retiring only a dispatched
    /// connection generation when it times out or drops with no external receive progress.
    pub(crate) async fn probe<Q, R, F: Future<Output = Result<R, tonic::Status>>>(
        &self,
        mut req: tonic::Request<Q>,
        call: impl FnOnce(tonic::Request<Q>) -> F,
    ) -> Result<R, tonic::Status> {
        let kv = &self.kv;
        let prev = kv.retired_probe.swap(false, Ordering::AcqRel);
        let on = |b: &Arc<Self>| b.kv.active_streams.load(Ordering::Acquire) > 0;
        if !kv.sibling.get().is_some_and(on) {
            return call(req).await;
        }
        let used: ProbeCall = Arc::default();
        req.extensions_mut().insert(Arc::clone(&used));
        let rx = |e: &End| e.rx_seq.load(Ordering::Acquire);
        let live = self.live_ready().map(|c| (rx(&c.end), c.end));
        let w = self.connect_timeout.min(Duration::from_secs(2));
        let wait = live.as_ref().map_or(w, |_| Duration::from_secs(4));
        let (mut status, timed_out) = match timeout(wait, call(req)).await {
            Ok(Err(e)) if is_conn_err(&e, true) => (e, false),
            Ok(Ok(r)) => {
                let _ = used.end.get().map(|e| e.note_rx(true));
                return Ok(r);
            }
            Ok(Err(e)) => return Err(e),
            Err(_) => (keep_alive_timeout_status(), true),
        };
        let mut count = true;
        if let (Some(p), Some((seq, at))) = (used.end.get(), used.sent.get()) {
            let lb = live.filter(|(_, l)| Arc::ptr_eq(l, p));
            let b = lb.map_or(*seq, |x| x.0);
            let (short, mut st) = (timed_out && at.elapsed() < wait / 2, unpoison(&self.live));
            if rx(p) != b || short || st.as_ref().is_some_and(|c| !Arc::ptr_eq(&c.end, p)) {
                return Err(status);
            }
            tracing::warn!("primary {} unresponsive; retiring", peer_of(&self.origin));
            count = st.take().is_some();
            p.retire();
        } else if self.live_ready().is_some() {
            return Err(status);
        }
        kv.prefer_primary.fetch_or(prev, Ordering::AcqRel);
        kv.retired_probe.fetch_or(!prev && count, Ordering::Release);
        let v = MetadataValue::from_static(KV_RETIRED);
        status.metadata_mut().insert(KV_HDR, v);
        Err(status)
    }

    fn fail_recv(kv: &mut Option<KvGuard>, err: BoxError) -> BoxError {
        let p = kv.take().and_then(|g| g.1.upgrade());
        if let Some(p) = p.filter(|p| p.live_ready().is_some()) {
            p.kv.prefer_primary.store(true, Ordering::Release);
            let mut s = tonic::Status::from_error(err);
            s.metadata_mut()
                .insert(KV_HDR, MetadataValue::from_static(KV_FAILOVER));
            return Box::new(s);
        }
        err
    }
}

#[derive(Debug)]
struct KvGuard(Arc<AtomicUsize>, Weak<Shared>);

impl Drop for KvGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The write and the head are polled together so a peer that answers before reading the whole
/// request is heard.
async fn exchange(
    response: client::ResponseFuture,
    stream: SendStream<Bytes>,
    body: tonic::body::Body,
    end: Arc<End>,
    ended: bool,
    mut kv: Option<KvGuard>,
    mut gate: Option<(client::SendRequest<Bytes>, ProbeCall)>,
) -> Result<Response<RecvBody>, BoxError> {
    let probe = gate.is_some();
    let mut response = pin!(response);
    let mut write = (!ended).then(|| BodyWrite::new(stream, body, probe));
    let head = poll_fn(|cx| {
        if let Some(pending) = &mut write {
            match Pin::new(pending).poll(cx) {
                Poll::Ready(Ok(())) => write = None,
                Poll::Ready(Err(Unwritten::Stream)) => {
                    write = None;
                    gate = None;
                }
                Poll::Ready(Err(Unwritten::Body(e))) => return Poll::Ready(Err(e)),
                Poll::Pending => {}
            }
        }
        if write.is_none() {
            if let Some(Poll::Ready(r)) = gate.as_mut().map(|(q, _)| q.poll_ready(cx)) {
                let rx = end.rx_seq.load(Ordering::Acquire);
                let g = gate.take().filter(|_| r.is_ok());
                let _ = g.map(|(_, u)| u.sent.set((rx, Instant::now())));
            }
        }
        response.as_mut().poll(cx).map(Ok)
    })
    .await?
    .map_err(|e| end.failure(e))?;
    end.note_rx(!probe);
    let (mut parts, stream) = head.into_parts();
    if redact_grpc_status(&mut parts.headers) || stream.is_end_stream() {
        write = None;
        kv = None;
    }
    let kv = (kv, probe);
    Ok(Response::from_parts(
        parts,
        RecvBody {
            stream,
            write,
            end,
            kv,
        },
    ))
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
    fn new(stream: SendStream<Bytes>, body: tonic::body::Body, started: bool) -> Self {
        Self {
            stream,
            body,
            next: None,
            pending: None,
            started,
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
            let data = data.map_err(|e| Shared::fail_recv(&mut this.kv.0, this.end.failure(e)))?;
            this.end.note_rx(!this.kv.1);
            this.stream
                .flow_control()
                .release_capacity(data.len())
                .map_err(|e| Shared::fail_recv(&mut this.kv.0, this.end.failure(e)))?;
            return Poll::Ready(Some(Ok(Frame::data(data))));
        }
        let trailers = ready!(this.stream.poll_trailers(cx));
        match trailers.map_err(|e| Shared::fail_recv(&mut this.kv.0, this.end.failure(e)))? {
            Some(mut trailers) => {
                this.end.note_rx(!this.kv.1);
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
