//! Dynamic SNI TLS certificate resolution and multi-port listener management
//! for native Kubernetes Gateway API support.
//!
//! [`DynamicSniResolver`] swaps compiled certificate tables atomically through
//! [`ArcSwap`] with zero downtime on active connections, validating every PEM
//! certificate chain, private key, RFC 1123 hostname pattern, and X.509 SAN
//! coverage fail-closed before publishing. [`ListenerManager`] reconciles
//! desired HTTP/HTTPS listener bindings by updating SNI certificates in place
//! without rebinding sockets, binding new ports resiliently, and concurrently
//! draining removed or protocol-changed ports.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    future::Future,
    io,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    body::Body,
    http::{header::CONNECTION, HeaderValue, StatusCode, Version},
    response::{IntoResponse, Response},
    Extension, Router,
};
use axum_server::{
    accept::{Accept, NoDelayAcceptor},
    tls::TlsInfo,
    tls_rustls::RustlsConfig,
    Handle,
};
use bytes::Bytes;
use futures::{future::join_all, task::AtomicWaker};
use futures_util::future::{ready, Either, Ready};
use http_body::{Body as HttpBody, Frame, SizeHint};
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, UnixTime},
    server::{
        danger::ClientCertVerifier, ClientHello, NoServerSessionStorage, ResolvesServerCert,
        WebPkiClientVerifier,
    },
    sign::CertifiedKey,
    RootCertStore, ServerConfig,
};
use sha2::{Digest, Sha256};
use smg_gateway_api::compiler::CompiledClientValidation;
use thiserror::Error;
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::{watch, Mutex},
    task::JoinHandle,
};
use tower::Service;
use tracing::{info, warn};
use x509_parser::prelude::{FromDer, GeneralName, X509Certificate};

use crate::server::{
    connection_limit::{BoundedListener, ConnectionLimitAcceptor},
    connection_timeouts::{ConnectionTimeoutAcceptor, ConnectionTimeouts},
    install_crypto_provider,
};

/// Errors returned when validating certificates/hostnames or reconciling listeners.
#[derive(Debug, Error)]
pub enum ListenerError {
    #[error("certificate PEM contains no certificates")]
    EmptyCertificateChain,
    #[error("invalid certificate PEM: {0}")]
    InvalidCertificatePem(String),
    #[error("invalid client CA certificate PEM: {0}")]
    InvalidClientCaPem(String),
    #[error("invalid private key PEM: {0}")]
    InvalidPrivateKey(String),
    #[error("certificate public key does not match private key: {0}")]
    KeyMismatch(String),
    #[error("certificate SANs do not cover SNI hostname pattern '{0}'")]
    CertificateHostnameMismatch(String),
    #[error("invalid SNI hostname pattern '{0}'")]
    InvalidHostname(String),
    #[error("duplicate normalized SNI hostname pattern '{0}'")]
    DuplicateHostname(String),
    #[error("duplicate listener binding for port {0}")]
    DuplicatePort(u16),
    #[error("failed to build rustls ServerConfig: {0}")]
    TlsConfig(String),
    #[error("failed to bind listener on {addr}: {source}")]
    Bind { addr: SocketAddr, source: io::Error },
    #[error("failed to start listener on {addr}: {source}")]
    ServerSetup { addr: SocketAddr, source: io::Error },
    #[error("failed to bind {} listener(s): {}", .0.len(), format_listener_errors(.0))]
    BindErrors(Vec<ListenerError>),
}

fn format_listener_errors(errors: &[ListenerError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// PEM-encoded TLS certificate chain and private key pair.
///
/// [`fmt::Debug`] redacts private key material so it cannot leak into logs.
#[derive(Clone, PartialEq, Eq)]
pub struct PemKeyPair {
    pub cert_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

impl fmt::Debug for PemKeyPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PemKeyPair")
            .field("cert_pem_len", &self.cert_pem.len())
            .field("key_pem", &"<redacted>")
            .finish()
    }
}

/// Desired SNI certificate table (and optional frontend client-certificate
/// validation) for an HTTPS listener.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SniTableConfig {
    /// Hostname (`api.example.com`) or wildcard (`*.example.com`) entries.
    pub certificates: BTreeMap<String, PemKeyPair>,
    /// Optional fallback certificate used when SNI matches no entry.
    pub default: Option<PemKeyPair>,
    /// Optional frontend client-certificate validation CA bundle (GEP-91).
    pub client_validation: Option<CompiledClientValidation>,
}

/// Verified peer client-certificate identity extracted once per mTLS
/// connection and injected into request extensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientCertIdentity {
    /// RFC 4514 string representation of the leaf certificate Subject DN.
    pub subject: String,
    /// URI Subject Alternative Names (including any SPIFFE ID).
    pub uri_sans: Vec<String>,
    /// Lowercased DNS Subject Alternative Names.
    pub dns_sans: Vec<String>,
    /// SHA-256 fingerprint of the leaf certificate DER bytes.
    pub sha256: [u8; 32],
}

impl ClientCertIdentity {
    /// Parses a verified leaf certificate's DER bytes into a
    /// [`ClientCertIdentity`].
    pub fn from_der(der: &[u8]) -> Result<Self, ListenerError> {
        let (rem, cert) = X509Certificate::from_der(der)
            .map_err(|err| ListenerError::InvalidCertificatePem(err.to_string()))?;
        if !rem.is_empty() {
            return Err(ListenerError::InvalidCertificatePem(format!(
                "trailing {} bytes after client DER certificate",
                rem.len()
            )));
        }
        let subject = cert.subject().to_string();
        let san_ext = cert
            .subject_alternative_name()
            .map_err(|err| ListenerError::InvalidCertificatePem(err.to_string()))?;
        let mut uri_sans = Vec::new();
        let mut dns_sans = Vec::new();
        if let Some(ext) = san_ext {
            for name in &ext.value.general_names {
                match name {
                    GeneralName::URI(uri) if !uri.is_empty() => {
                        uri_sans.push((*uri).to_owned());
                    }
                    GeneralName::DNSName(dns) if dns.is_ascii() && !dns.is_empty() => {
                        dns_sans.push(dns.to_ascii_lowercase());
                    }
                    _ => {}
                }
            }
        }
        let sha256: [u8; 32] = Sha256::digest(der).into();
        Ok(Self {
            subject,
            uri_sans,
            dns_sans,
            sha256,
        })
    }

    /// Returns the first SPIFFE URI SAN (`spiffe://...`), if present.
    pub fn spiffe_uri(&self) -> Option<&str> {
        self.uri_sans
            .iter()
            .map(String::as_str)
            .find(|uri| uri.starts_with("spiffe://"))
    }

    /// Returns the lowercase hexadecimal SHA-256 fingerprint of the leaf
    /// certificate DER.
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.sha256 {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }
}

/// Active frontend client-certificate validation policy shared between
/// [`ActiveHttpsState`] and every [`ClientCertService`] on that listener.
#[derive(Clone, Debug)]
struct ActiveClientValidation {
    /// Monotonic per-manager generation (starting at `1`, never reused) so a
    /// freshly accepted connection can skip duplicate chain verification on its
    /// first request when the active policy has not changed since accept.
    generation: u64,
    digest: [u8; 32],
    verifier: Arc<dyn ClientCertVerifier>,
}

/// Bounded fallback deadline for closing a stale HTTP/2 connection if the peer
/// withholds DATA flow-control credit so the `421` body never completes.
const STALE_H2_FORCE_CLOSE_DEADLINE: Duration = Duration::from_secs(1);

/// Per-connection coordination handle allowing [`ArmCloseOnDropBody`] to force
/// an HTTP/2 connection closed after its `421 Misdirected Request` response
/// body has finished queuing and a post-arm transport flush completes — or
/// after [`STALE_H2_FORCE_CLOSE_DEADLINE`] if the peer withholds HTTP/2 DATA
/// flow-control credit indefinitely — so pooled HTTP/2 clients do not remain
/// stuck receiving `421`.
///
/// Note: because hyper/axum-server does not expose per-connection HTTP/2
/// `GOAWAY` control to Tower services, signaling read-EOF closes the HTTP/2
/// connection as a whole (including any other in-flight streams on that
/// connection).
#[derive(Debug)]
struct StaleCloseHandle {
    /// Incremented on every non-empty transport write.
    write_seq: AtomicU64,
    /// Target `write_seq` at or above which a post-arm `poll_flush` closes the
    /// stream (`u64::MAX` while unarmed).
    close_after_seq: AtomicU64,
    /// Set once a post-arm flush has satisfied `close_after_seq`, or once the
    /// bounded fallback deadline expires.
    closed: AtomicBool,
    /// Set when an HTTP/2 `421` response is created so [`CloseOnStaleStream`]
    /// starts its bounded fallback deadline independently of DATA credit.
    deadline_armed: AtomicBool,
    read_waker: AtomicWaker,
}

impl Default for StaleCloseHandle {
    fn default() -> Self {
        Self {
            write_seq: AtomicU64::new(0),
            close_after_seq: AtomicU64::new(u64::MAX),
            closed: AtomicBool::new(false),
            deadline_armed: AtomicBool::new(false),
            read_waker: AtomicWaker::new(),
        }
    }
}

impl StaleCloseHandle {
    fn current_write_seq(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    fn arm_deadline(&self) {
        if !self.deadline_armed.swap(true, Ordering::SeqCst) {
            self.read_waker.wake();
        }
    }

    fn arm_close_after(&self, seq_before_send: u64) {
        let target = seq_before_send.saturating_add(1);
        self.close_after_seq.fetch_min(target, Ordering::SeqCst);
        // Always wake the connection task so h2 runs a post-arm poll_complete
        // -> poll_flush cycle; only that post-arm flush sets `closed`, so an
        // unrelated pre-arm flush on another worker thread cannot cut off the
        // queued 421 DATA/END_STREAM frame.
        self.read_waker.wake();
    }

    fn on_written(&self) {
        self.write_seq.fetch_add(1, Ordering::Release);
    }

    fn on_flushed(&self) {
        let written = self.write_seq.load(Ordering::SeqCst);
        if written >= self.close_after_seq.load(Ordering::SeqCst)
            && !self.closed.swap(true, Ordering::SeqCst)
        {
            self.read_waker.wake();
        }
    }

    fn force_close(&self) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.read_waker.wake();
        }
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn closed_or_park(&self, waker: &Waker) -> bool {
        if self.is_closed() {
            return true;
        }
        self.read_waker.register(waker);
        self.is_closed()
    }

    fn is_deadline_armed(&self) -> bool {
        self.deadline_armed.load(Ordering::Acquire)
    }
}

/// Response body wrapper for stale HTTP/2 `421` rejections that arms
/// [`StaleCloseHandle`] only on drop — after hyper has polled and queued the
/// final `END_STREAM` frame of the `421` response — and waits for a post-arm
/// transport flush so unrelated concurrent writes/flushes on a busy HTTP/2
/// connection cannot cut off the `421` response before it is flushed.
struct ArmCloseOnDropBody {
    inner: Body,
    close: Arc<StaleCloseHandle>,
    seq_before_send: u64,
}

impl ArmCloseOnDropBody {
    fn new(inner: Body, close: Arc<StaleCloseHandle>) -> Self {
        let seq_before_send = close.current_write_seq();
        Self {
            inner,
            close,
            seq_before_send,
        }
    }
}

impl HttpBody for ArmCloseOnDropBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let before = self.close.current_write_seq();
        let poll = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(poll, Poll::Ready(Some(Ok(_)))) {
            self.seq_before_send = before;
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for ArmCloseOnDropBody {
    fn drop(&mut self) {
        self.close.arm_close_after(self.seq_before_send);
    }
}

/// Stream wrapper that cleanly reports EOF to the reader once a `421` stale
/// HTTP/2 response has finished queuing and been flushed (or once the bounded
/// fallback deadline expires if the peer withholds DATA flow-control credit).
#[derive(Debug)]
struct CloseOnStaleStream<S> {
    inner: S,
    close: Arc<StaleCloseHandle>,
    force_close_after: Duration,
    force_close_deadline: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<S> CloseOnStaleStream<S> {
    fn new(inner: S, close: Arc<StaleCloseHandle>) -> Self {
        Self {
            inner,
            close,
            force_close_after: STALE_H2_FORCE_CLOSE_DEADLINE,
            force_close_deadline: None,
        }
    }

    #[cfg(test)]
    fn with_deadline(inner: S, close: Arc<StaleCloseHandle>, force_close_after: Duration) -> Self {
        Self {
            inner,
            close,
            force_close_after,
            force_close_deadline: None,
        }
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for CloseOnStaleStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.close.closed_or_park(cx.waker()) {
            return Poll::Ready(Ok(()));
        }
        if self.close.is_deadline_armed() {
            let after = self.force_close_after;
            let sleep = self
                .force_close_deadline
                .get_or_insert_with(|| Box::pin(tokio::time::sleep(after)));
            if sleep.as_mut().poll(cx).is_ready() {
                self.close.force_close();
                return Poll::Ready(Ok(()));
            }
        }
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for CloseOnStaleStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let poll = Pin::new(&mut self.inner).poll_write(cx, buf);
        if let Poll::Ready(Ok(n)) = &poll {
            if *n > 0 {
                self.close.on_written();
            }
        }
        poll
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let poll = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        if let Poll::Ready(Ok(n)) = &poll {
            if *n > 0 {
                self.close.on_written();
            }
        }
        poll
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let poll = Pin::new(&mut self.inner).poll_flush(cx);
        if matches!(poll, Poll::Ready(Ok(()))) {
            self.close.on_flushed();
        }
        poll
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// Acceptor wrapper placed beneath `RustlsAcceptor` so every accepted TLS
/// connection lazily extracts [`ClientCertIdentity`] once from
/// [`axum_server::tls::TlsInfo::peer_certificates`] and injects it into every
/// request on that connection, while re-verifying peer certificates once per
/// CA digest change and closing stale keep-alive/HTTP2 connections if
/// validation fails.
#[derive(Clone, Debug)]
struct ClientCertAcceptor<A> {
    inner: A,
    active_validation: Arc<ArcSwap<Option<ActiveClientValidation>>>,
}

impl<A> ClientCertAcceptor<A> {
    fn new(inner: A, active_validation: Arc<ArcSwap<Option<ActiveClientValidation>>>) -> Self {
        Self {
            inner,
            active_validation,
        }
    }
}

impl<A, I, S> Accept<I, S> for ClientCertAcceptor<A>
where
    A: Accept<I, S>,
    A::Future: Send + 'static,
    A::Stream: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    A::Service: Send + 'static,
{
    type Stream = CloseOnStaleStream<A::Stream>;
    type Service = ClientCertService<A::Service>;
    type Future = Pin<Box<dyn Future<Output = io::Result<(Self::Stream, Self::Service)>> + Send>>;

    fn accept(&self, stream: I, service: S) -> Self::Future {
        // Capture the active policy generation BEFORE the handshake begins so
        // a concurrent CA rotation can never cause a pre-rotation handshake to
        // skip re-verification on its first request (`update_in_place` reloads
        // `RustlsConfig` before publishing the new generation).
        let accept_gen = (**self.active_validation.load())
            .as_ref()
            .map_or(0, |v| v.generation);
        let active_validation = Arc::clone(&self.active_validation);
        let inner = self.inner.accept(stream, service);
        Box::pin(async move {
            let (stream, service) = inner.await?;
            let close_handle = Arc::new(StaleCloseHandle::default());
            Ok((
                CloseOnStaleStream::new(stream, Arc::clone(&close_handle)),
                ClientCertService::new(service, accept_gen, active_validation, close_handle),
            ))
        })
    }
}

/// Cached result of verifying a connection's peer certificate chain against a
/// specific client-CA trust-store digest.
#[derive(Clone, Copy, Debug)]
struct VerificationCacheEntry {
    digest: [u8; 32],
    valid: bool,
}

type VerificationCache = Arc<ArcSwap<Option<VerificationCacheEntry>>>;

/// Per-connection Tower service that parses [`ClientCertIdentity`] at most once
/// from the connection's `Arc<TlsInfo>` extension, attaches it to every request
/// served on that connection, and re-verifies the peer certificate chain once
/// whenever the active client-CA digest changes. Connections whose peer
/// certificate is missing or no longer trusted are rejected with
/// `421 Misdirected Request` and closed cleanly (HTTP/1.x `Connection: close`,
/// HTTP/2 stream close after the `421` body finishes queuing and flushing).
#[derive(Clone, Debug)]
struct ClientCertService<S> {
    inner: S,
    identity: Arc<OnceLock<Option<ClientCertIdentity>>>,
    accept_gen: u64,
    verified_for: VerificationCache,
    active_validation: Arc<ArcSwap<Option<ActiveClientValidation>>>,
    close_handle: Arc<StaleCloseHandle>,
}

impl<S> ClientCertService<S> {
    fn new(
        inner: S,
        accept_gen: u64,
        active_validation: Arc<ArcSwap<Option<ActiveClientValidation>>>,
        close_handle: Arc<StaleCloseHandle>,
    ) -> Self {
        Self {
            inner,
            identity: Arc::new(OnceLock::new()),
            accept_gen,
            verified_for: Arc::new(ArcSwap::from_pointee(None)),
            active_validation,
            close_handle,
        }
    }
}

impl<S, B> Service<http::Request<B>> for ClientCertService<S>
where
    S: Service<http::Request<B>, Response = Response>,
{
    type Response = Response;
    type Error = S::Error;
    type Future = Either<Ready<Result<Response, S::Error>>, S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: http::Request<B>) -> Self::Future {
        let identity = self.identity.get_or_init(|| {
            let info = req.extensions().get::<Arc<TlsInfo>>()?;
            let leaf_der = info.peer_certificates.first()?;
            match ClientCertIdentity::from_der(leaf_der) {
                Ok(identity) => Some(identity),
                Err(err) => {
                    warn!(error = %err, "failed to parse verified client certificate DER");
                    None
                }
            }
        });
        let active = self.active_validation.load();
        if let Some(active) = (**active).as_ref() {
            let is_valid = match **self.verified_for.load() {
                Some(entry) if entry.digest == active.digest => entry.valid,
                None if self.accept_gen != 0
                    && self.accept_gen == active.generation
                    && identity.is_some() =>
                {
                    // Handshake already succeeded under this exact active
                    // verifier generation; seed the cache without verifying
                    // the peer chain a second time.
                    self.verified_for
                        .store(Arc::new(Some(VerificationCacheEntry {
                            digest: active.digest,
                            valid: true,
                        })));
                    true
                }
                _ => {
                    let valid = if identity.is_none() {
                        false
                    } else {
                        req.extensions()
                            .get::<Arc<TlsInfo>>()
                            .and_then(|info| info.peer_certificates.split_first())
                            .is_some_and(|(leaf, intermediates)| {
                                let leaf_der = CertificateDer::from(leaf.as_ref());
                                let intermediate_ders: Vec<CertificateDer<'_>> = intermediates
                                    .iter()
                                    .map(|cert| CertificateDer::from(cert.as_ref()))
                                    .collect();
                                active
                                    .verifier
                                    .verify_client_cert(
                                        &leaf_der,
                                        &intermediate_ders,
                                        UnixTime::now(),
                                    )
                                    .is_ok()
                            })
                    };
                    self.verified_for
                        .store(Arc::new(Some(VerificationCacheEntry {
                            digest: active.digest,
                            valid,
                        })));
                    valid
                }
            };
            if !is_valid {
                const MSG: &str =
                    "client certificate validation policy changed; reconnect required";
                let resp = if req.version() < Version::HTTP_2 {
                    let mut resp = (StatusCode::MISDIRECTED_REQUEST, MSG).into_response();
                    resp.headers_mut()
                        .insert(CONNECTION, HeaderValue::from_static("close"));
                    resp
                } else {
                    self.close_handle.arm_deadline();
                    let body =
                        ArmCloseOnDropBody::new(Body::from(MSG), Arc::clone(&self.close_handle));
                    let mut resp = Response::new(Body::new(body));
                    *resp.status_mut() = StatusCode::MISDIRECTED_REQUEST;
                    resp
                };
                return Either::Left(ready(Ok(resp)));
            }
        }
        if let Some(identity) = identity {
            req.extensions_mut().insert(identity.clone());
        }
        Either::Right(self.inner.call(req))
    }
}

#[derive(Debug)]
struct WildcardEntry {
    /// Wildcard suffix including the leading dot (e.g. `".example.com"`).
    suffix: String,
    cert: Arc<CertifiedKey>,
    /// Pre-lowercased ASCII DNS SANs extracted from the leaf certificate.
    dns_sans: Vec<String>,
}

#[derive(Debug, Default)]
struct SniTable {
    exact: HashMap<String, Arc<CertifiedKey>>,
    /// Wildcard entries ordered longest-suffix-first so the most specific
    /// wildcard covering the requested hostname wins.
    wildcards: Vec<WildcardEntry>,
    default: Option<Arc<CertifiedKey>>,
}

impl SniTable {
    fn compile(config: &SniTableConfig) -> Result<Self, ListenerError> {
        let mut exact = HashMap::new();
        let mut wildcard_map: HashMap<String, (Arc<CertifiedKey>, Vec<String>)> = HashMap::new();

        for (raw_pattern, pair) in &config.certificates {
            let normalized = normalize_pattern(raw_pattern)?;
            if let Some(suffix) = normalized.strip_prefix('*') {
                if wildcard_map.contains_key(suffix) {
                    return Err(ListenerError::DuplicateHostname(normalized));
                }
                let certified = Arc::new(parse_certified_key(pair)?);
                let dns_sans = extract_leaf_dns_sans(&certified)?;
                verify_dns_sans_cover_pattern(&dns_sans, &normalized)?;
                wildcard_map.insert(suffix.to_owned(), (certified, dns_sans));
            } else {
                if exact.contains_key(&normalized) {
                    return Err(ListenerError::DuplicateHostname(normalized));
                }
                let certified = Arc::new(parse_certified_key(pair)?);
                let dns_sans = extract_leaf_dns_sans(&certified)?;
                verify_dns_sans_cover_pattern(&dns_sans, &normalized)?;
                exact.insert(normalized, certified);
            }
        }

        let mut wildcards: Vec<WildcardEntry> = wildcard_map
            .into_iter()
            .map(|(suffix, (cert, dns_sans))| WildcardEntry {
                suffix,
                cert,
                dns_sans,
            })
            .collect();
        wildcards.sort_by(|a, b| {
            b.suffix
                .len()
                .cmp(&a.suffix.len())
                .then_with(|| a.suffix.cmp(&b.suffix))
        });

        let default = match &config.default {
            Some(pair) => Some(Arc::new(parse_certified_key(pair)?)),
            None => None,
        };

        Ok(Self {
            exact,
            wildcards,
            default,
        })
    }

    fn resolve(&self, sni: Option<&str>) -> Option<Arc<CertifiedKey>> {
        if let Some(raw) = sni {
            let trimmed = raw.trim().trim_end_matches('.');
            if !trimmed.is_empty() && !trimmed.starts_with('.') {
                let host: Cow<'_, str> = if trimmed.bytes().any(|b| b.is_ascii_uppercase()) {
                    Cow::Owned(trimmed.to_ascii_lowercase())
                } else {
                    Cow::Borrowed(trimmed)
                };
                if let Some(cert) = self.exact.get(host.as_ref()) {
                    return Some(Arc::clone(cert));
                }
                for entry in &self.wildcards {
                    if host.len() > entry.suffix.len()
                        && host.ends_with(entry.suffix.as_str())
                        && entry
                            .dns_sans
                            .iter()
                            .any(|san| normalized_san_covers_pattern(san, host.as_ref()))
                    {
                        return Some(Arc::clone(&entry.cert));
                    }
                }
            }
        }
        self.default.as_ref().map(Arc::clone)
    }
}

/// Lock-free `ArcSwap`-backed [`ResolvesServerCert`] with Gateway API SNI
/// precedence (`exact > longest *.wildcard > optional default`) and fail-closed
/// live certificate rotation.
#[derive(Debug)]
pub struct DynamicSniResolver {
    table: ArcSwap<SniTable>,
}

impl DynamicSniResolver {
    /// Compiles and validates `config`, returning a ready resolver.
    pub fn from_config(config: &SniTableConfig) -> Result<Self, ListenerError> {
        let compiled = SniTable::compile(config)?;
        Ok(Self::from_compiled(compiled))
    }

    fn from_compiled(table: SniTable) -> Self {
        Self {
            table: ArcSwap::from_pointee(table),
        }
    }

    /// Validates and atomically swaps in `config`. On any validation error,
    /// the previously active certificates remain intact.
    pub fn update(&self, config: &SniTableConfig) -> Result<(), ListenerError> {
        let compiled = SniTable::compile(config)?;
        self.swap_compiled(compiled);
        Ok(())
    }

    fn swap_compiled(&self, table: SniTable) {
        self.table.store(Arc::new(table));
    }

    /// Resolves a hostname using Gateway API SNI precedence.
    pub fn resolve_hostname(&self, sni: Option<&str>) -> Option<Arc<CertifiedKey>> {
        self.table.load().resolve(sni)
    }

    /// Builds a rustls [`ServerConfig`] backed by this dynamic SNI resolver and
    /// optional frontend client-certificate validation (`AllowValidOnly`).
    pub fn build_server_config(
        self: &Arc<Self>,
        alpn_protocols: Vec<Vec<u8>>,
        client_validation: Option<&CompiledClientValidation>,
    ) -> Result<Arc<ServerConfig>, ListenerError> {
        let verifier = client_validation.map(build_client_verifier).transpose()?;
        self.build_server_config_with_verifier(alpn_protocols, verifier)
    }

    fn build_server_config_with_verifier(
        self: &Arc<Self>,
        alpn_protocols: Vec<Vec<u8>>,
        verifier: Option<Arc<dyn ClientCertVerifier>>,
    ) -> Result<Arc<ServerConfig>, ListenerError> {
        install_crypto_provider();
        let builder = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
            .with_safe_default_protocol_versions()
            .map_err(|err| ListenerError::TlsConfig(err.to_string()))?;
        let mut config = match verifier {
            Some(verifier) => builder
                .with_client_cert_verifier(verifier)
                .with_cert_resolver(Arc::clone(self) as Arc<dyn ResolvesServerCert>),
            None => builder
                .with_no_client_auth()
                .with_cert_resolver(Arc::clone(self) as Arc<dyn ResolvesServerCert>),
        };
        config.alpn_protocols = alpn_protocols;
        // Disable TLS 1.2 session-ID and TLS 1.3 ticket resumption so live
        // certificate and client-CA rotations take effect immediately on every
        // new connection rather than reusing cached sessions issued under a
        // revoked or replaced certificate or CA.
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
        Ok(Arc::new(config))
    }
}

impl ResolvesServerCert for DynamicSniResolver {
    fn resolve(&self, client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.resolve_hostname(client_hello.server_name())
    }
}

/// Logical listener port injected into request extensions on every socket
/// managed by [`ListenerManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ListenerPort(pub u16);

/// Transport security (`true` for HTTPS/TLS, `false` for plaintext HTTP)
/// injected into request extensions on every socket managed by
/// [`ListenerManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ListenerSocketTls(pub bool);

/// Protocol served by a dynamic Gateway API listener.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListenerProtocol {
    Http,
    Https(SniTableConfig),
}

/// Desired listener binding reconciled by [`ListenerManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerBinding {
    /// Port to bind (`0` requests an ephemeral OS-assigned port).
    pub port: u16,
    pub protocol: ListenerProtocol,
}

/// Shared runtime configuration applied to every managed listener.
#[derive(Clone, Debug)]
pub struct ListenerSetConfig {
    /// Local IP address on which dynamic listeners bind.
    pub bind_ip: IpAddr,
    /// Graceful drain deadline for removed listeners and shutdown.
    pub graceful_shutdown_timeout: Duration,
    /// Connection-level header-read and idle keep-alive bounds.
    pub connection_timeouts: ConnectionTimeouts,
    /// Per-listener concurrent connection bound (`0` = unbounded).
    pub max_connections: usize,
    /// ALPN protocols advertised on HTTPS listeners.
    pub alpn_protocols: Vec<Vec<u8>>,
}

impl Default for ListenerSetConfig {
    fn default() -> Self {
        Self {
            bind_ip: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            graceful_shutdown_timeout: Duration::from_secs(30),
            connection_timeouts: ConnectionTimeouts::from_secs(30, 90),
            max_connections: 0,
            alpn_protocols: vec![b"h2".to_vec(), b"http/1.1".to_vec()],
        }
    }
}

fn build_client_verifier(
    validation: &CompiledClientValidation,
) -> Result<Arc<dyn ClientCertVerifier>, ListenerError> {
    install_crypto_provider();
    let mut roots = RootCertStore::empty();
    for pem in &validation.ca_pems {
        let mut count = 0usize;
        for item in CertificateDer::pem_slice_iter(pem) {
            let cert = item.map_err(|err| ListenerError::InvalidClientCaPem(err.to_string()))?;
            roots
                .add(cert)
                .map_err(|err| ListenerError::InvalidClientCaPem(err.to_string()))?;
            count += 1;
        }
        if count == 0 {
            return Err(ListenerError::InvalidClientCaPem(
                "client CA PEM contains no certificates".to_owned(),
            ));
        }
    }
    if roots.is_empty() {
        return Err(ListenerError::InvalidClientCaPem(
            "client CA trust store is empty".to_owned(),
        ));
    }
    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::new(ring::default_provider()))
        .build()
        .map_err(|err| ListenerError::TlsConfig(err.to_string()))
}

enum PreparedProtocol {
    Http,
    Https {
        table: SniTable,
        client_validation: Option<ActiveClientValidation>,
    },
}

struct ActiveHttpsState {
    resolver: Arc<DynamicSniResolver>,
    rustls_cfg: RustlsConfig,
    /// Shared active client-CA verifier and BLAKE3 digest, or `None` when
    /// client-certificate validation is disabled. Read by [`ClientCertService`]
    /// to revalidate existing keep-alive/HTTP2 connections once per CA digest
    /// change and reject/close stale connections whose peer certs are no longer
    /// trusted.
    active_client_validation: Arc<ArcSwap<Option<ActiveClientValidation>>>,
}

impl ActiveHttpsState {
    fn update_in_place(
        &mut self,
        port: u16,
        table: SniTable,
        new_validation: Option<ActiveClientValidation>,
        reloaded_cfg: Option<Arc<ServerConfig>>,
    ) {
        self.resolver.swap_compiled(table);
        if let Some(new_cfg) = reloaded_cfg {
            // Reload rustls first so any connection accepted after publishing
            // the new verifier is guaranteed to negotiate under `new_cfg`.
            let client_auth = new_validation.is_some();
            self.rustls_cfg.reload_from_config(new_cfg);
            self.active_client_validation
                .store(Arc::new(new_validation));
            info!(
                port,
                client_auth, "hot-reloaded HTTPS listener client-certificate validation"
            );
        }
    }
}

struct SignalOnDrop(watch::Sender<bool>);

impl Drop for SignalOnDrop {
    fn drop(&mut self) {
        let _ = self.0.send(true);
    }
}

struct ActiveListener {
    local_addr: SocketAddr,
    handle: Handle<SocketAddr>,
    join_handle: Option<JoinHandle<()>>,
    done_rx: watch::Receiver<bool>,
    https: Option<ActiveHttpsState>,
    /// Monotonic generation incremented only when a new TCP socket is bound in
    /// [`ListenerManager::spawn_listener`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "read by unit tests to prove in-place reload retains the socket"
        )
    )]
    bind_generation: u64,
    /// Once `graceful_shutdown` has been signaled, dropping the handle wrapper
    /// (for example because a caller cancelled `reconcile` or `shutdown_all`)
    /// must NOT call immediate `Handle::shutdown()` and abort in-flight work.
    draining: bool,
}

impl ActiveListener {
    fn begin_graceful_drain(&mut self, timeout: Option<Duration>) {
        self.draining = true;
        self.handle.graceful_shutdown(timeout);
    }
}

impl Drop for ActiveListener {
    fn drop(&mut self) {
        if !self.draining {
            self.handle.shutdown();
        }
    }
}

struct ReconcilePlan {
    prepared: Vec<(u16, PreparedProtocol)>,
    seen_ports: HashSet<u16>,
}

fn prepare_desired(
    desired: Vec<ListenerBinding>,
    next_validation_generation: &AtomicU64,
) -> Result<ReconcilePlan, ListenerError> {
    let mut prepared = Vec::with_capacity(desired.len());
    let mut seen_ports = HashSet::with_capacity(desired.len());
    for binding in desired {
        if !seen_ports.insert(binding.port) {
            return Err(ListenerError::DuplicatePort(binding.port));
        }
        let proto = match binding.protocol {
            ListenerProtocol::Http => PreparedProtocol::Http,
            ListenerProtocol::Https(sni) => {
                let table = SniTable::compile(&sni)?;
                let client_validation = sni
                    .client_validation
                    .as_ref()
                    .map(|cv| {
                        Ok(ActiveClientValidation {
                            generation: next_validation_generation.fetch_add(1, Ordering::Relaxed),
                            verifier: build_client_verifier(cv)?,
                            digest: cv.digest,
                        })
                    })
                    .transpose()?;
                PreparedProtocol::Https {
                    table,
                    client_validation,
                }
            }
        };
        prepared.push((binding.port, proto));
    }
    Ok(ReconcilePlan {
        prepared,
        seen_ports,
    })
}

#[derive(Clone)]
struct PendingDrain {
    local_addr: SocketAddr,
    done_rx: watch::Receiver<bool>,
}

/// Manages a dynamic set of HTTP and SNI-aware HTTPS listeners backed by a
/// shared Axum [`Router`].
pub struct ListenerManager {
    router: Router,
    config: ListenerSetConfig,
    /// Serializes whole `reconcile` and `shutdown_all` calls so a listener
    /// rebound after a protocol-change drain cannot outlive a newer
    /// reconcile or shutdown that ran during the drain.
    lifecycle: Mutex<()>,
    active: Mutex<HashMap<u16, ActiveListener>>,
    /// Completion channels (with bound addresses) for listeners currently
    /// draining so cancelled or concurrent `shutdown_all` calls never return
    /// while a drain is pending, and a retry of the same port waits for its
    /// own pending drain instead of failing with `EADDRINUSE`.
    /// Always acquired after `active` (never before).
    draining: Mutex<Vec<PendingDrain>>,
    next_bind_generation: AtomicU64,
    next_validation_generation: AtomicU64,
}

impl ListenerManager {
    /// Creates a new manager serving `router` on every dynamically reconciled port.
    pub fn new(router: Router, config: ListenerSetConfig) -> Self {
        Self {
            router,
            config,
            lifecycle: Mutex::new(()),
            active: Mutex::new(HashMap::new()),
            draining: Mutex::new(Vec::new()),
            next_bind_generation: AtomicU64::new(1),
            next_validation_generation: AtomicU64::new(1),
        }
    }

    /// Reconciles running listeners to match `desired`:
    /// - Validates every binding and compiles all TLS certificates (including
    ///   X.509 SAN hostname coverage) fail-closed before mutating any listener.
    /// - Applies all infallible in-place HTTPS SNI certificate swaps first so
    ///   an unbindable port never blocks certificate rotation on healthy ports.
    /// - Signals graceful shutdown upfront on all removed and protocol-changed
    ///   ports, releases the internal map lock, and drains them concurrently.
    /// - Binds brand-new and protocol-changed ports independently, collecting
    ///   any bind errors into [`ListenerError::BindErrors`] while keeping all
    ///   valid updates active.
    ///
    /// Concurrent `reconcile` and [`ListenerManager::shutdown_all`] calls run
    /// one at a time, in lock order; [`ListenerManager::active_addr`] stays
    /// available while a call drains.
    pub async fn reconcile(&self, desired: Vec<ListenerBinding>) -> Result<(), ListenerError> {
        let ReconcilePlan {
            prepared,
            seen_ports,
        } = prepare_desired(desired, &self.next_validation_generation)?;
        let _lifecycle = self.lifecycle.lock().await;

        let mut removed = Vec::new();
        let mut protocol_changed = Vec::new();
        let mut awaiting_pending_drain = Vec::new();
        let mut brand_new_ephemeral = Vec::new();
        let mut bind_errors = Vec::new();

        {
            // Lock `draining` alongside `active` upfront so no `.await` sits
            // between removing listeners from `active` and calling
            // `begin_graceful_drain`.
            let mut active = self.active.lock().await;
            let mut draining = self.draining.lock().await;
            draining.retain(|p| !*p.done_rx.borrow());
            // Pre-build every reloaded rustls `ServerConfig` BEFORE mutating
            // `active`, `removed`, or `protocol_changed`, so a `TlsConfig`
            // error never drops an active listener without graceful drain.
            let mut reloaded_configs: HashMap<u16, Arc<ServerConfig>> = HashMap::new();
            for (port, proto) in &prepared {
                let PreparedProtocol::Https {
                    client_validation, ..
                } = proto
                else {
                    continue;
                };
                let existing_https =
                    active.get(port).and_then(|l| l.https.as_ref()).or_else(|| {
                        if *port != 0 && !seen_ports.contains(&0) {
                            active
                                .get(&0)
                                .filter(|l| l.local_addr.port() == *port)
                                .and_then(|l| l.https.as_ref())
                        } else {
                            None
                        }
                    });
                let Some(https) = existing_https else {
                    continue;
                };
                let new_digest = client_validation.as_ref().map(|cv| cv.digest);
                let current_digest = (**https.active_client_validation.load())
                    .as_ref()
                    .map(|cv| cv.digest);
                if new_digest != current_digest {
                    let new_cfg = https.resolver.build_server_config_with_verifier(
                        self.config.alpn_protocols.clone(),
                        client_validation
                            .as_ref()
                            .map(|cv| Arc::clone(&cv.verifier)),
                    )?;
                    reloaded_configs.insert(*port, new_cfg);
                }
            }

            let mut unmatched = Vec::new();

            for (port, proto) in prepared {
                match (active.get_mut(&port).map(|l| &mut l.https), proto) {
                    (Some(None), PreparedProtocol::Http) => {}
                    (
                        Some(Some(https)),
                        PreparedProtocol::Https {
                            table,
                            client_validation,
                        },
                    ) => {
                        https.update_in_place(
                            port,
                            table,
                            client_validation,
                            reloaded_configs.remove(&port),
                        );
                    }
                    (Some(_), new_proto) => {
                        if let Some(old) = active.remove(&port) {
                            protocol_changed.push((port, old, new_proto));
                        }
                    }
                    (None, new_proto) => {
                        unmatched.push((port, new_proto));
                    }
                }
            }

            let removed_ports: Vec<u16> = active
                .keys()
                .copied()
                .filter(|port| !seen_ports.contains(port))
                .collect();
            for port in removed_ports {
                if let Some(listener) = active.remove(&port) {
                    removed.push((port, listener));
                }
            }

            let mut brand_new_explicit = Vec::with_capacity(unmatched.len());
            for (port, new_proto) in unmatched {
                if port == 0 {
                    // Defer port-0 binds until after all explicit-port binds
                    // and rebinds finish so the OS cannot assign an explicit
                    // port from this reconcile to a port-0 listener.
                    brand_new_ephemeral.push(new_proto);
                    continue;
                }
                // If an explicit port matches the actual OS-assigned port of a
                // retiring ephemeral (`port == 0`) listener, reuse it in place
                // when the protocol matches (avoiding a drain outage) or route
                // it through drain-then-bind on a protocol change.
                if let Some(pos) = removed
                    .iter()
                    .position(|(old_port, old)| *old_port == 0 && old.local_addr.port() == port)
                {
                    let (_, mut old) = removed.swap_remove(pos);
                    let same_protocol = matches!(
                        (old.https.is_some(), &new_proto),
                        (false, PreparedProtocol::Http) | (true, PreparedProtocol::Https { .. })
                    );
                    if same_protocol {
                        if let (
                            Some(https),
                            PreparedProtocol::Https {
                                table,
                                client_validation,
                            },
                        ) = (&mut old.https, new_proto)
                        {
                            https.update_in_place(
                                port,
                                table,
                                client_validation,
                                reloaded_configs.remove(&port),
                            );
                        }
                        active.insert(port, old);
                    } else {
                        protocol_changed.push((port, old, new_proto));
                    }
                    continue;
                }
                // If a previous cancelled reconcile or shutdown is still
                // draining a listener bound to this port, wait for those
                // pending drains before binding instead of hitting EADDRINUSE.
                let matching_drains: Vec<watch::Receiver<bool>> = draining
                    .iter()
                    .filter(|p| p.local_addr.port() == port && !*p.done_rx.borrow())
                    .map(|p| p.done_rx.clone())
                    .collect();
                if matching_drains.is_empty() {
                    brand_new_explicit.push((port, new_proto));
                } else {
                    awaiting_pending_drain.push((port, matching_drains, new_proto));
                }
            }

            let timeout = Some(self.config.graceful_shutdown_timeout);
            for (_, listener) in &mut removed {
                listener.begin_graceful_drain(timeout);
                draining.push(PendingDrain {
                    local_addr: listener.local_addr,
                    done_rx: listener.done_rx.clone(),
                });
            }
            for (_, old, _) in &mut protocol_changed {
                old.begin_graceful_drain(timeout);
                draining.push(PendingDrain {
                    local_addr: old.local_addr,
                    done_rx: old.done_rx.clone(),
                });
            }

            for (port, proto) in brand_new_explicit {
                match self.spawn_listener(port, proto) {
                    Ok(spawned) => {
                        active.insert(port, spawned);
                    }
                    Err(err) => {
                        warn!(port, error = %err, "failed to bind new Gateway API listener");
                        bind_errors.push(err);
                    }
                }
            }
        }

        let drain_removed = Self::await_drained(removed);
        // Publish each successful rebind into `active` as soon as its port
        // finishes draining and rebinding, rather than waiting for unrelated
        // removed ports to finish draining.
        let rebind_changed = join_all(protocol_changed.into_iter().map(
            |(port, old, new_proto)| async move {
                Self::await_single_drain(port, old).await;
                match self.spawn_listener(port, new_proto) {
                    Ok(spawned) => {
                        self.active.lock().await.insert(port, spawned);
                        None
                    }
                    Err(err) => {
                        warn!(
                            port,
                            error = %err,
                            "failed to rebind protocol-changed Gateway API listener"
                        );
                        Some(err)
                    }
                }
            },
        ));
        let bind_after_pending = join_all(awaiting_pending_drain.into_iter().map(
            |(port, wait_rxs, new_proto)| async move {
                join_all(wait_rxs.into_iter().map(|mut rx| async move {
                    let _ = rx.wait_for(|done| *done).await;
                }))
                .await;
                match self.spawn_listener(port, new_proto) {
                    Ok(spawned) => {
                        self.active.lock().await.insert(port, spawned);
                        None
                    }
                    Err(err) => {
                        warn!(
                            port,
                            error = %err,
                            "failed to bind Gateway API listener after pending drain"
                        );
                        Some(err)
                    }
                }
            },
        ));
        let ((), rebind_errors, pending_bind_errors) =
            tokio::join!(drain_removed, rebind_changed, bind_after_pending);
        bind_errors.extend(rebind_errors.into_iter().flatten());
        bind_errors.extend(pending_bind_errors.into_iter().flatten());

        if !brand_new_ephemeral.is_empty() {
            let mut active = self.active.lock().await;
            for proto in brand_new_ephemeral {
                match self.spawn_listener(0, proto) {
                    Ok(spawned) => {
                        active.insert(0, spawned);
                    }
                    Err(err) => {
                        warn!(port = 0, error = %err, "failed to bind ephemeral Gateway API listener");
                        bind_errors.push(err);
                    }
                }
            }
        }

        self.draining.lock().await.retain(|p| !*p.done_rx.borrow());

        if !bind_errors.is_empty() {
            return Err(ListenerError::BindErrors(bind_errors));
        }

        Ok(())
    }

    /// Returns the actual bound socket address for `port`, if currently active.
    pub async fn active_addr(&self, port: u16) -> Option<SocketAddr> {
        self.active.lock().await.get(&port).map(|l| l.local_addr)
    }

    /// Returns the monotonic socket bind generation for `port`, incremented
    /// only when a new TCP socket is bound.
    #[cfg(test)]
    pub(crate) async fn bind_generation(&self, port: u16) -> Option<u64> {
        self.active
            .lock()
            .await
            .get(&port)
            .map(|l| l.bind_generation)
    }

    /// Gracefully drains and stops all managed listeners concurrently.
    pub async fn shutdown_all(&self) {
        let timeout = Some(self.config.graceful_shutdown_timeout);
        // Signal already-active listeners before awaiting `lifecycle` so
        // untouched ports stop accepting immediately, while retaining their
        // drain completion handles in manager-owned state if this call is
        // cancelled before draining finishes.
        self.drain_active_into_pending(timeout).await;

        let _lifecycle = self.lifecycle.lock().await;
        self.drain_active_into_pending(timeout).await;

        let pending: Vec<watch::Receiver<bool>> = {
            let mut draining = self.draining.lock().await;
            draining.retain(|p| !*p.done_rx.borrow());
            draining.iter().map(|p| p.done_rx.clone()).collect()
        };
        join_all(pending.into_iter().map(|mut rx| async move {
            let _ = rx.wait_for(|done| *done).await;
        }))
        .await;
        self.draining.lock().await.retain(|p| !*p.done_rx.borrow());
    }

    async fn drain_active_into_pending(&self, timeout: Option<Duration>) {
        let mut active = self.active.lock().await;
        if active.is_empty() {
            return;
        }
        let mut draining = self.draining.lock().await;
        draining.retain(|p| !*p.done_rx.borrow());
        for (_, mut listener) in active.drain() {
            listener.begin_graceful_drain(timeout);
            draining.push(PendingDrain {
                local_addr: listener.local_addr,
                done_rx: listener.done_rx.clone(),
            });
        }
    }

    fn spawn_listener(
        &self,
        port: u16,
        proto: PreparedProtocol,
    ) -> Result<ActiveListener, ListenerError> {
        let requested_addr = SocketAddr::new(self.config.bind_ip, port);
        let std_listener =
            StdTcpListener::bind(requested_addr).map_err(|source| ListenerError::Bind {
                addr: requested_addr,
                source,
            })?;
        std_listener
            .set_nonblocking(true)
            .map_err(|source| ListenerError::Bind {
                addr: requested_addr,
                source,
            })?;
        let local_addr = std_listener
            .local_addr()
            .map_err(|source| ListenerError::Bind {
                addr: requested_addr,
                source,
            })?;

        let handle = Handle::new();
        let (done_tx, done_rx) = watch::channel(false);
        let is_tls = matches!(proto, PreparedProtocol::Https { .. });
        let make_service = self
            .router
            .clone()
            .layer(Extension(ListenerPort(port)))
            .layer(Extension(ListenerSocketTls(is_tls)))
            .into_make_service_with_connect_info::<SocketAddr>();
        let timeouts = self.config.connection_timeouts;
        let max_connections = self.config.max_connections;

        let (https, join_handle) = match proto {
            PreparedProtocol::Http => {
                let server = axum_server::from_tcp(std_listener).map_err(|source| {
                    ListenerError::ServerSetup {
                        addr: local_addr,
                        source,
                    }
                })?;
                let acceptor = ConnectionLimitAcceptor::new(
                    ConnectionTimeoutAcceptor::new(NoDelayAcceptor::new(), timeouts),
                    BoundedListener::GatewayApi,
                    max_connections,
                );
                let serve_handle = handle.clone();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "ListenerManager owns the JoinHandle and drains and awaits every listener on removal or shutdown"
                )]
                let task = tokio::spawn(async move {
                    let _done = SignalOnDrop(done_tx);
                    if let Err(err) = server
                        .acceptor(acceptor)
                        .handle(serve_handle)
                        .serve(make_service)
                        .await
                    {
                        warn!(%local_addr, error = %err, "dynamic HTTP listener exited with error");
                    }
                });
                (None, task)
            }
            PreparedProtocol::Https {
                table,
                client_validation,
            } => {
                let resolver = Arc::new(DynamicSniResolver::from_compiled(table));
                let verifier = client_validation
                    .as_ref()
                    .map(|cv| Arc::clone(&cv.verifier));
                let active_client_validation = Arc::new(ArcSwap::from_pointee(client_validation));
                let server_cfg = resolver.build_server_config_with_verifier(
                    self.config.alpn_protocols.clone(),
                    verifier,
                )?;
                let rustls_cfg = RustlsConfig::from_config(server_cfg);
                let server = axum_server::from_tcp_rustls(std_listener, rustls_cfg.clone())
                    .map_err(|source| ListenerError::ServerSetup {
                        addr: local_addr,
                        source,
                    })?;
                let serve_handle = handle.clone();
                let acceptor_validation = Arc::clone(&active_client_validation);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "ListenerManager owns the JoinHandle and drains and awaits every listener on removal or shutdown"
                )]
                let task = tokio::spawn(async move {
                    let _done = SignalOnDrop(done_tx);
                    if let Err(err) = server
                        .map(|acceptor| {
                            ConnectionLimitAcceptor::new(
                                ConnectionTimeoutAcceptor::new(
                                    acceptor.acceptor(ClientCertAcceptor::new(
                                        NoDelayAcceptor::new(),
                                        acceptor_validation,
                                    )),
                                    timeouts,
                                ),
                                BoundedListener::GatewayApi,
                                max_connections,
                            )
                        })
                        .handle(serve_handle)
                        .serve(make_service)
                        .await
                    {
                        warn!(%local_addr, error = %err, "dynamic HTTPS listener exited with error");
                    }
                });
                (
                    Some(ActiveHttpsState {
                        resolver,
                        rustls_cfg,
                        active_client_validation,
                    }),
                    task,
                )
            }
        };

        let bind_generation = self.next_bind_generation.fetch_add(1, Ordering::Relaxed);
        info!(
            %local_addr,
            tls = https.is_some(),
            client_auth = https
                .as_ref()
                .is_some_and(|h| h.active_client_validation.load().is_some()),
            "started dynamic Gateway API listener"
        );
        Ok(ActiveListener {
            local_addr,
            handle,
            join_handle: Some(join_handle),
            done_rx,
            https,
            bind_generation,
            draining: false,
        })
    }

    async fn await_drained(listeners: Vec<(u16, ActiveListener)>) {
        join_all(
            listeners
                .into_iter()
                .map(|(port, listener)| Self::await_single_drain(port, listener)),
        )
        .await;
    }

    async fn await_single_drain(port: u16, mut listener: ActiveListener) {
        let local_addr = listener.local_addr;
        if let Some(join_handle) = listener.join_handle.take() {
            if let Err(err) = join_handle.await {
                warn!(port, %local_addr, error = %err, "dynamic listener task panicked during drain");
            } else {
                info!(port, %local_addr, "drained dynamic Gateway API listener");
            }
        }
        drop(listener);
    }
}

pub(crate) fn normalize_pattern(raw: &str) -> Result<String, ListenerError> {
    if !raw.is_ascii() {
        return Err(ListenerError::InvalidHostname(raw.to_owned()));
    }
    let candidate = raw.strip_suffix('.').unwrap_or(raw);
    if candidate.is_empty() || candidate.len() > 253 {
        return Err(ListenerError::InvalidHostname(raw.to_owned()));
    }
    let normalized = candidate.to_ascii_lowercase();
    let host_part = normalized.strip_prefix("*.").unwrap_or(&normalized);
    if host_part.is_empty() {
        return Err(ListenerError::InvalidHostname(raw.to_owned()));
    }
    for label in host_part.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(ListenerError::InvalidHostname(raw.to_owned()));
        }
    }
    Ok(normalized)
}

fn extract_leaf_dns_sans(certified: &CertifiedKey) -> Result<Vec<String>, ListenerError> {
    let leaf_der = certified
        .cert
        .first()
        .ok_or(ListenerError::EmptyCertificateChain)?;
    let (_, cert) = X509Certificate::from_der(leaf_der.as_ref())
        .map_err(|err| ListenerError::InvalidCertificatePem(err.to_string()))?;
    let san_ext = cert
        .subject_alternative_name()
        .map_err(|err| ListenerError::InvalidCertificatePem(err.to_string()))?;
    let mut dns_sans = Vec::new();
    if let Some(ext) = san_ext {
        for name in &ext.value.general_names {
            if let GeneralName::DNSName(dns) = name {
                // Keep trailing dots intact: rustls-webpki does not match a
                // trailing-dot DNS SAN against a non-dotted client SNI name.
                if dns.is_ascii() && !dns.is_empty() {
                    dns_sans.push(dns.to_ascii_lowercase());
                }
            }
        }
    }
    Ok(dns_sans)
}

fn verify_dns_sans_cover_pattern(
    dns_sans: &[String],
    normalized_pattern: &str,
) -> Result<(), ListenerError> {
    let covered = dns_sans
        .iter()
        .any(|san| normalized_san_covers_pattern(san, normalized_pattern));
    if !covered {
        return Err(ListenerError::CertificateHostnameMismatch(
            normalized_pattern.to_owned(),
        ));
    }
    Ok(())
}

fn normalized_san_covers_pattern(san: &str, normalized_pattern: &str) -> bool {
    if san.is_empty() {
        return false;
    }
    if let Some(pattern_suffix) = normalized_pattern.strip_prefix("*.") {
        return pattern_suffix.contains('.') && san == normalized_pattern;
    }
    if san == normalized_pattern {
        return true;
    }
    if let Some(san_suffix) = san.strip_prefix("*.") {
        if san_suffix.contains('.') {
            if let Some((left_label, rest)) = normalized_pattern.split_once('.') {
                return !left_label.is_empty() && rest == san_suffix;
            }
        }
    }
    false
}

fn parse_certified_key(pair: &PemKeyPair) -> Result<CertifiedKey, ListenerError> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&pair.cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| ListenerError::InvalidCertificatePem(err.to_string()))?;
    if certs.is_empty() {
        return Err(ListenerError::EmptyCertificateChain);
    }
    for (idx, cert) in certs.iter().enumerate() {
        let (rem, _) = X509Certificate::from_der(cert.as_ref()).map_err(|err| {
            ListenerError::InvalidCertificatePem(format!("certificate #{idx}: {err}"))
        })?;
        if !rem.is_empty() {
            return Err(ListenerError::InvalidCertificatePem(format!(
                "certificate #{idx}: trailing {} bytes after DER certificate",
                rem.len()
            )));
        }
    }

    let key_der = PrivateKeyDer::from_pem_slice(&pair.key_pem)
        .map_err(|err| ListenerError::InvalidPrivateKey(err.to_string()))?;

    let signing_key = ring::default_provider()
        .key_provider
        .load_private_key(key_der)
        .map_err(|err| ListenerError::InvalidPrivateKey(err.to_string()))?;

    let certified = CertifiedKey::new(certs, signing_key);
    certified
        .keys_match()
        .map_err(|err| ListenerError::KeyMismatch(err.to_string()))?;
    Ok(certified)
}

#[cfg(test)]
#[path = "../../tests/unit/gateway_api/listeners/tests.rs"]
mod tests;
