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
    net::IpAddr,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
    },
    task::{ready, Context, Poll, Waker},
    time::Duration,
};

use h2::{client, Reason, RecvStream, SendStream};
use http_body::Frame;
use http_body_util::{BodyExt as _, Full};
use rustls::{
    crypto::{ring, CryptoProvider},
    pki_types::{pem::PemObject, CertificateDer, DnsName, PrivateKeyDer, ServerName},
    server::ParsedCertificate,
    version::{TLS12, TLS13},
    ClientConfig, RootCertStore,
};
use smg_worker::worker::{EngineDial, GrpcPolicyRefusal, GrpcSendPolicy};
use tokio::time::{timeout, timeout_at, Instant};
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
use tracing::{debug, info, warn};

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
    kv: Option<Failover>,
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
        let request = Request::from_parts(parts, ());
        let ended = body.is_end_stream();
        let shared = Arc::clone(&self.shared);
        let policy = self.policy.clone();
        Box::pin(async move {
            let mut connection = shared.ready().await?;
            // A queued call or a retained client's Abort can outlive plaintext permission.
            if let Some(policy) = &policy {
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
            let kv = shared.failover(policy);
            exchange(response, stream, body, connection.end, ended, kv).await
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

/// Grace beyond `connect_timeout` so a live dial delivers its own error before waiters evict it.
const DIAL_SLOT_GRACE: Duration = Duration::from_millis(50);

/// Cap on sibling subscribe setup, leaving headroom inside the worker's 500 ms contact grace.
const SIBLING_FALLBACK_WAIT: Duration = Duration::from_millis(200);

/// Primary liveness probe cadence and timeouts while a sibling stream is active (8+4+2 = 14s < 15s).
const PRIMARY_VERIFY_IDLE: Duration = Duration::from_secs(8);
const PRIMARY_VERIFY_TIMEOUT: Duration = Duration::from_secs(4);
const PRIMARY_REDIAL_VERIFY_WAIT: Duration = Duration::from_secs(2);

type DialTask = tokio::task::JoinHandle<Result<Connection, BoxError>>;
type DialState = (Option<DialFailure>, Option<(Instant, DialTask)>);

#[derive(Default)]
struct KvState {
    sibling: OnceLock<Arc<Shared>>,
    primary: Option<Weak<Shared>>,
    probe_path: OnceLock<&'static str>,
    prefer_primary: AtomicUsize,
    active_streams: AtomicUsize,
    watcher: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

fn unpoison<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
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
    windows: (u32, u32),
    kv: KvState,
    /// The connection the clones share: the latest dial's, `None` before
    /// the first.
    live: Mutex<Option<Connection>>,
    /// Held for the length of a dial; holds the last failure and any in-flight dial task so a
    /// cancelled caller leaves the dial running for the next caller.
    dial: tokio::sync::Mutex<DialState>,
    /// Dials finished so far: a caller reads it before queuing for the
    /// lock and knows, once it holds the lock, whether a dial ended while
    /// it waited.
    dials: AtomicU64,
    dial_gen: AtomicU64,
    /// Test hook: holding it parks the dial task before dialing.
    #[cfg(test)]
    dial_gate: Arc<tokio::sync::Mutex<()>>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        let _ = self.dial.get_mut().1.take().inspect(|(_, t)| t.abort());
        let _ = unpoison(&self.kv.watcher).take().inspect(|t| t.abort());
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

    /// Lazy KV-event sibling for direct IP endpoints with the 4 MiB stream / 1.5 GiB connection
    /// window profile. Hostname endpoints (ClusterIP Services, multi-A DNS) retain the primary
    /// connection so subscriptions stay pinned to the same backend engine.
    pub(crate) fn kv_event_sibling(&self) -> Self {
        let s = &self.shared;
        let host = s.origin.host().unwrap_or_default().trim_matches(['[', ']']);
        if s.windows == connection::KV_WINDOWS || host.parse::<IpAddr>().is_err() {
            return self.clone();
        }
        let shared = Arc::clone(s.kv.sibling.get_or_init(|| {
            Arc::new(Shared {
                origin: s.origin.clone(),
                authorization: s.authorization.clone(),
                connect_timeout: s.connect_timeout,
                tls: s.tls.clone(),
                windows: connection::KV_WINDOWS,
                kv: KvState {
                    primary: Some(Arc::downgrade(s)),
                    ..Default::default()
                },
                live: Mutex::new(None),
                dial: tokio::sync::Mutex::new(DialState::default()),
                dials: AtomicU64::new(0),
                dial_gen: AtomicU64::new(0),
                #[cfg(test)]
                dial_gate: Arc::new(tokio::sync::Mutex::new(())),
            })
        }));
        let policy = self.policy.clone();
        Self { shared, policy }
    }

    /// Runs `attempt` on the KV-event sibling, then once on the primary if the sibling's transport
    /// fails (dial, h2, keep-alive) or gives no response head within `SIBLING_FALLBACK_WAIT` (which
    /// spans the sibling's dial). Engine statuses and policy refusals pass through as is; post-head
    /// sibling transport drops fail over the next subscribe to primary when `probe_path` confirms
    /// primary health, and active sibling streams probe/retire an idle unresponsive primary.
    pub(crate) async fn subscribe_kv_with_fallback<Fut, T>(
        &self,
        probe_path: &'static str,
        mut attempt: impl FnMut(Self) -> Fut,
    ) -> Result<T, tonic::Status>
    where
        Fut: Future<Output = Result<T, tonic::Status>>,
    {
        let sib = self.kv_event_sibling();
        let pref = &self.shared.kv.prefer_primary;
        let take = || pref.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if Arc::ptr_eq(&self.shared, &sib.shared) || take().is_ok() {
            return attempt(self.clone()).await;
        }
        let _ = sib.shared.kv.probe_path.set(probe_path);
        let wait = sib.shared.connect_timeout.min(SIBLING_FALLBACK_WAIT);
        let reason = match timeout(wait, attempt(sib.clone())).await {
            Ok(Ok(stream)) => {
                self.watch_primary(&sib.shared, probe_path);
                return Ok(stream);
            }
            Ok(Err(s)) if is_sib_err(&s) => s.to_string(),
            Ok(Err(status)) => return Err(status),
            Err(elapsed) => elapsed.to_string(),
        };
        info!("KV-event sibling to {} failed: {reason}", sib.peer());
        attempt(self.clone()).await
    }

    #[expect(clippy::disallowed_methods, reason = "primary watcher; aborts on drop")]
    fn watch_primary(&self, sibling: &Arc<Shared>, path: &'static str) {
        let mut slot = unpoison(&self.shared.kv.watcher);
        if slot.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let (pw, sw) = (Arc::downgrade(&self.shared), Arc::downgrade(sibling));
        let pol = self.policy.clone();
        *slot = Some(tokio::spawn(async move {
            let mut since = Instant::now();
            let rx = |c: &Connection| *unpoison(&c.end.last_rx);
            let ok = |s: &Shared| s.kv.active_streams.load(Ordering::Acquire) > 0 && s.is_live();
            while let Some((shared, s)) = pw.upgrade().zip(sw.upgrade()) {
                if !ok(&s) && unpoison(&shared.kv.watcher).take_if(|_| !ok(&s)).is_some() {
                    return;
                }
                let live = shared.live();
                let before = live.as_ref().and_then(rx);
                let age = before.unwrap_or(since).max(since).elapsed();
                if age < PRIMARY_VERIFY_IDLE {
                    drop((shared, s, live));
                    tokio::time::sleep(PRIMARY_VERIFY_IDLE - age).await;
                    continue;
                }
                let policy = pol.clone();
                let ch = Channel { shared, policy };
                if ch.probe_once(path, PRIMARY_VERIFY_TIMEOUT).await == Some(false)
                    && !live.as_ref().is_some_and(|c| rx(c) > before)
                {
                    warn!("primary connection to {} unresponsive; retiring", ch.peer());
                    let _ = live.as_ref().inspect(|c| ch.shared.retire(Some(c)));
                    let redial = ch.shared.connect_timeout.min(PRIMARY_REDIAL_VERIFY_WAIT);
                    if ch.probe_once(path, redial).await == Some(false) {
                        ch.shared.kv.prefer_primary.fetch_add(1, Ordering::AcqRel);
                        ch.shared.retire(None);
                        s.retire(None);
                        continue;
                    }
                }
                since = Instant::now();
            }
        }));
    }

    async fn probe_once(&self, path: &'static str, wait: Duration) -> Option<bool> {
        let body = tonic::body::Body::new(Full::new(Bytes::from_static(&[0; 5])));
        let req = Request::post(path)
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .body(body)
            .ok()?;
        let mut ch = self.clone();
        let call = async { ch.call(req).await?.into_body().collect().await };
        match timeout(wait, call).await {
            Ok(Ok(_)) => Some(true),
            Ok(Err(e)) if e.downcast_ref().and_then(policy_refusal).is_some() => None,
            _ => Some(false),
        }
    }
}

fn is_sib_err(s: &tonic::Status) -> bool {
    sources(s).any(|e| e.is::<ConnectError>() || e.is::<h2::Error>() || e.is::<KeepAliveTimeout>())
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
            windows: connection::STD_WINDOWS,
            kv: KvState::default(),
            live: Mutex::new(None),
            dial: tokio::sync::Mutex::new(DialState::default()),
            dials: AtomicU64::new(0),
            dial_gen: AtomicU64::new(0),
            #[cfg(test)]
            dial_gate: Arc::new(tokio::sync::Mutex::new(())),
        }))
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
        if let (true, Some(failure)) = (dialled_meanwhile, last_dial.0.as_ref()) {
            return Err(ConnectError(std::io::Error::other(failure.clone()).into()).into());
        }
        let done = last_dial.1.take_if(|(_, h)| h.is_finished());
        if let Some(live) = done.and_then(|_| self.live_ready()) {
            return Ok(live);
        }
        let mut allow_retry = last_dial.1.is_some();
        let dialled = loop {
            let (deadline, handle) = last_dial.1.get_or_insert_with(|| self.spawn_dial());
            let waited = timeout_at(*deadline, handle).await;
            let _ = last_dial.1.take().inspect(|(_, h)| h.abort());
            if let Ok(Ok(res)) = waited {
                break res;
            }
            self.dial_gen.fetch_add(1, Ordering::AcqRel);
            if std::mem::replace(&mut allow_retry, false) {
                continue;
            }
            let err = DialFailure::timed_out(&peer_of(&self.origin), self.connect_timeout);
            break Err(err.into());
        };
        last_dial.0 = dialled
            .as_ref()
            .err()
            .map(|error| DialFailure::replay_of(error.as_ref()));
        self.dials.fetch_add(1, Ordering::Release);
        Ok(dialled.map_err(ConnectError)?)
    }

    #[expect(clippy::disallowed_methods, reason = "bounded dial; aborted on drop")]
    fn spawn_dial(self: &Arc<Self>) -> (Instant, DialTask) {
        let id = self.dial_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let dl = RequestDeadline::after(self.connect_timeout);
        let deadline =
            RequestDeadline::after_from(dl.at(), self.connect_timeout.min(DIAL_SLOT_GRACE)).at();
        let weak = Arc::downgrade(self);
        let (origin, tls, win) = (self.origin.clone(), self.tls.clone(), self.windows);
        #[cfg(test)]
        let gate = Arc::clone(&self.dial_gate);
        let task = tokio::spawn(async move {
            #[cfg(test)]
            drop(gate.lock().await);
            let res = connection::connect(&origin, dl, tls.as_ref(), win).await;
            if let (Ok(c), Some(s)) = (&res, weak.upgrade()) {
                let mut g = unpoison(&s.live);
                if s.dial_gen.load(Ordering::Acquire) == id && g.replace(c.clone()).is_some() {
                    let p = peer_of(&s.origin);
                    info!("re-dialled {p} after its connection ended");
                }
            }
            res
        });
        (deadline, task)
    }

    /// Dials the origin and publishes the connection to the clones.
    async fn dial(&self) -> Result<Connection, BoxError> {
        let dl = RequestDeadline::after(self.connect_timeout);
        let connection =
            connection::connect(&self.origin, dl, self.tls.as_ref(), self.windows).await?;
        let previous = self
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(connection.clone());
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
        let mut c = self.live()?;
        (!matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))).then_some(c)
    }

    fn is_live(&self) -> bool {
        self.live_ready().is_some()
    }

    fn failover(self: &Arc<Self>, policy: Option<Arc<dyn GrpcSendPolicy>>) -> Option<Failover> {
        let shared = self.kv.primary.as_ref()?.upgrade()?;
        let path = *self.kv.probe_path.get()?;
        self.kv.active_streams.fetch_add(1, Ordering::AcqRel);
        let ch = Channel { shared, policy };
        Some(Failover::Armed(ch, path, KvGuard(Arc::clone(self))))
    }

    fn retire(&self, exp: Option<&Connection>) {
        let c = unpoison(&self.live).take_if(|l| exp.is_none_or(|e| Arc::ptr_eq(&l.end, &e.end)));
        let _ = c.as_ref().or(exp).inspect(|c| c.end.retire());
    }
}

type FramePoll = Poll<Option<Result<Frame<Bytes>, BoxError>>>;

struct KvGuard(Arc<Shared>);

impl Drop for KvGuard {
    fn drop(&mut self) {
        self.0.kv.active_streams.fetch_sub(1, Ordering::AcqRel);
    }
}

enum Failover {
    Armed(Channel, &'static str, KvGuard),
    Checking(Pin<Box<dyn Future<Output = Option<BoxError>> + Send>>),
    Done,
}

impl fmt::Debug for Failover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Failover")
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
    mut kv: Option<Failover>,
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
    end.note_rx();
    let (mut parts, stream) = head.into_parts();
    if redact_grpc_status(&mut parts.headers) || stream.is_end_stream() {
        write = None;
        kv = None;
    }
    let body = RecvBody {
        stream,
        write,
        end,
        kv,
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

impl RecvBody {
    fn poll_kv(&mut self, cx: &mut Context<'_>) -> Option<FramePoll> {
        let fut = match &mut self.kv {
            Some(Failover::Done) => return Some(Poll::Ready(None)),
            Some(Failover::Checking(fut)) => fut,
            _ => return None,
        };
        Some(fut.as_mut().poll(cx).map(|res| {
            self.kv = Some(Failover::Done);
            let t = HeaderMap::from_iter([(GRPC_STATUS.clone(), HeaderValue::from_static("0"))]);
            Some(res.map_or(Ok(Frame::trailers(t)), Err))
        }))
    }

    fn fail(&mut self, cx: &mut Context<'_>, e: h2::Error) -> FramePoll {
        let err = self.end.failure(e);
        let Some(Failover::Armed(p, path, guard)) = self.kv.take() else {
            return Poll::Ready(Some(Err(err)));
        };
        drop(guard);
        self.kv = Some(Failover::Checking(Box::pin(async move {
            let wait = p.shared.connect_timeout.min(SIBLING_FALLBACK_WAIT);
            if p.shared.is_live() && p.probe_once(path, wait).await == Some(true) {
                p.shared.kv.prefer_primary.fetch_add(1, Ordering::AcqRel);
                return None;
            }
            Some(err)
        })));
        self.poll_kv(cx).unwrap_or(Poll::Pending)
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
        if let Some(poll) = this.poll_kv(cx) {
            return poll;
        }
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
            let data = match data {
                Ok(d) => d,
                Err(e) => return this.fail(cx, e),
            };
            this.end.note_rx();
            if let Err(e) = this.stream.flow_control().release_capacity(data.len()) {
                return this.fail(cx, e);
            }
            return Poll::Ready(Some(Ok(Frame::data(data))));
        }
        match ready!(this.stream.poll_trailers(cx)) {
            Ok(Some(mut trailers)) => {
                this.end.note_rx();
                redact_grpc_status(&mut trailers);
                Poll::Ready(Some(Ok(Frame::trailers(trailers))))
            }
            Ok(None) => Poll::Ready(None),
            Err(e) => this.fail(cx, e),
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
