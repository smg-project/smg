//! The server's TLS half: the start-up check of who can read a private key
//! file, server `rustls::ServerConfig` construction with optional inbound
//! client-certificate authentication (mTLS), per-connection peer certificate
//! identity extraction, and `--secrets-auto-reload` watching of server cert,
//! key, and client CA files.
//!
//! The process-level rustls crypto provider and the HTTP client constructors
//! that need it live in the worker crate (`smg_worker::connection::client_factory`),
//! which builds the worker-directed clients; [`crate::server`] re-exports
//! them.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    future::{pending, ready, Future, Ready},
    io,
    net::SocketAddr,
    path::{Path, PathBuf},
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    task::{Context, Poll},
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    extract::ConnectInfo,
    response::{IntoResponse, Response},
    Extension, Router,
};
use axum_server::{
    accept::Accept,
    tls::TlsInfo,
    tls_rustls::{RustlsAcceptor, RustlsConfig},
};
use futures_util::future::Either;
use http::{header::CONNECTION, HeaderValue, StatusCode, Version};
use hyper_util::{
    rt::{TokioExecutor, TokioIo, TokioTimer},
    server::conn::auto::Builder as AutoHttpBuilder,
    service::TowerToHyperService,
};
use openssl::x509::X509;
use parking_lot::Mutex;
use rustls::{
    crypto::ring,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, UnixTime},
    server::{danger::ClientCertVerifier, NoServerSessionStorage, WebPkiClientVerifier},
    RootCertStore, ServerConfig,
};
use sha2::{Digest, Sha256};
use smg_service_discovery::fs_watch::{directory_of, notify, settle, DirectoryWatch};
use tokio::{
    net::TcpListener as TokioTcpListener,
    sync::{mpsc, watch},
    task::{self, JoinSet},
    time,
};
use tower::Service;
use tracing::{error, info, warn};

use crate::{
    config::{RouterConfig, TlsClientAuthMode},
    secrets::watch_refused,
    server::{
        connection_limit::{BoundedListener, ConnectionLimitAcceptor},
        connection_timeouts::ConnectionTimeouts,
    },
};

/// How often a lost TLS watch directory (removed or moved away) is retried.
const REWATCH: Duration = Duration::from_secs(1);

/// Verified client certificate identity extracted from the peer leaf
/// certificate during an inbound TLS handshake and attached to every HTTP
/// request on that connection as a request extension.
///
/// Never forwarded upstream as HTTP headers by default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientCertIdentity {
    /// Subject distinguished name of the leaf certificate (`KEY=VALUE, ...`).
    pub subject: String,
    /// URI Subject Alternative Names (for example `spiffe://...`).
    pub uri_sans: Vec<String>,
    /// DNS Subject Alternative Names.
    pub dns_sans: Vec<String>,
    /// SHA-256 digest of the DER-encoded leaf certificate.
    pub sha256: [u8; 32],
}

impl ClientCertIdentity {
    /// Parses a DER-encoded X.509 leaf certificate into a [`ClientCertIdentity`].
    pub fn from_der(der: &[u8]) -> Option<Self> {
        let cert = X509::from_der(der).ok()?;
        let subject = cert
            .subject_name()
            .entries()
            .map(|entry| {
                let key = entry
                    .object()
                    .nid()
                    .short_name()
                    .map(str::to_string)
                    .unwrap_or_else(|_| entry.object().to_string());
                let value = String::from_utf8_lossy(entry.data().as_slice());
                format!("{key}={value}")
            })
            .collect::<Vec<_>>()
            .join(", ");

        let mut uri_sans = Vec::new();
        let mut dns_sans = Vec::new();
        if let Some(sans) = cert.subject_alt_names() {
            for san in sans {
                if let Some(uri) = san.uri().filter(|u| !u.is_empty()) {
                    uri_sans.push(uri.to_string());
                }
                if let Some(dns) = san.dnsname().filter(|d| !d.is_empty()) {
                    dns_sans.push(dns.to_ascii_lowercase());
                }
            }
        }

        let sha256: [u8; 32] = Sha256::digest(der).into();
        Some(Self {
            subject,
            uri_sans,
            dns_sans,
            sha256,
        })
    }

    /// Returns the first `spiffe://` URI SAN, if present.
    pub fn spiffe_uri(&self) -> Option<&str> {
        self.uri_sans
            .iter()
            .find(|uri| uri.starts_with("spiffe://"))
            .map(String::as_str)
    }
}

/// Output of [`build_server_config`]: the compiled `rustls::ServerConfig`
/// paired with its optional [`ClientCertVerifier`] so keep-alive connections
/// can re-verify against the exact same verifier after a CA reload.
pub(crate) struct BuiltServerConfig {
    pub(crate) config: Arc<ServerConfig>,
    pub(crate) verifier: Option<Arc<dyn ClientCertVerifier>>,
}

/// Builds a `rustls::ServerConfig` from PEM-encoded server certificate chain,
/// private key, and optional client CA PEM bundles.
///
/// When `client_ca_pems` is non-empty, builds a [`WebPkiClientVerifier`] in
/// either [`TlsClientAuthMode::Required`] (default) or
/// [`TlsClientAuthMode::Optional`] (`.allow_unauthenticated()`) mode, and
/// disables TLS session resumption so client-CA rotations take effect
/// immediately on the next handshake. TLS-only listeners (no client CAs) retain
/// rustls's default session resumption.
pub(crate) fn build_server_config(
    cert_pem: &[u8],
    key_pem: &[u8],
    client_ca_pems: &[Vec<u8>],
    client_auth: Option<TlsClientAuthMode>,
) -> Result<BuiltServerConfig, String> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(cert_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("Failed to parse server TLS certificate PEM: {e}"))?;
    if certs.is_empty() {
        return Err("Server TLS certificate PEM contains no certificates".to_string());
    }

    let mut keys: Vec<PrivateKeyDer<'static>> = PrivateKeyDer::pem_slice_iter(key_pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("Failed to parse server TLS private key PEM: {e}"))?;
    let key = match keys.len() {
        0 => return Err("Server TLS private key PEM contains no private keys".to_string()),
        1 => keys.remove(0),
        n => {
            return Err(format!(
                "Server TLS private key PEM contains {n} private keys; expected exactly 1"
            ))
        }
    };

    let provider = Arc::new(ring::default_provider());
    let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("Failed to configure TLS protocol versions: {e}"))?;

    let (builder, active_verifier) = if client_ca_pems.is_empty() {
        if client_auth.is_some() {
            return Err("--tls-client-auth requires --tls-client-ca-paths".to_string());
        }
        (builder.with_no_client_auth(), None)
    } else {
        let mut roots = RootCertStore::empty();
        for (index, ca_pem) in client_ca_pems.iter().enumerate() {
            let ca_certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(ca_pem)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("Failed to parse client CA PEM bundle #{index}: {e}"))?;
            if ca_certs.is_empty() {
                return Err(format!(
                    "Client CA PEM bundle #{index} contains no certificates"
                ));
            }
            for cert in ca_certs {
                roots.add(cert).map_err(|e| {
                    format!("Invalid client CA certificate in bundle #{index}: {e}")
                })?;
            }
        }
        let verifier_builder =
            WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider);
        let verifier = match client_auth.unwrap_or(TlsClientAuthMode::Required) {
            TlsClientAuthMode::Required => verifier_builder.build(),
            TlsClientAuthMode::Optional => verifier_builder.allow_unauthenticated().build(),
        }
        .map_err(|e| format!("Failed to build client certificate verifier: {e}"))?;
        (
            builder.with_client_cert_verifier(Arc::clone(&verifier)),
            Some(verifier),
        )
    };

    let mut config = builder
        .with_single_cert(certs, key)
        .map_err(|e| format!("Invalid server TLS certificate/key pair: {e}"))?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    if active_verifier.is_some() {
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
    }
    Ok(BuiltServerConfig {
        config: Arc::new(config),
        verifier: active_verifier,
    })
}

/// Content digest over the server cert, private key, and client CA bundles so
/// unchanged directory wake events do not rebuild or swap the active config.
pub(crate) fn bundle_digest(
    cert_pem: &[u8],
    key_pem: &[u8],
    client_ca_pems: &[Vec<u8>],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(cert_pem.len() as u64).to_le_bytes());
    hasher.update(cert_pem);
    hasher.update(&(key_pem.len() as u64).to_le_bytes());
    hasher.update(key_pem);
    hasher.update(&(client_ca_pems.len() as u64).to_le_bytes());
    for ca in client_ca_pems {
        hasher.update(&(ca.len() as u64).to_le_bytes());
        hasher.update(ca);
    }
    *hasher.finalize().as_bytes()
}

/// Active inbound client-certificate validation state shared between
/// [`TlsReloader`] and [`ClientCertIdentityService`].
pub(crate) struct ActiveClientValidation {
    digest: [u8; 32],
    verifier: Arc<dyn ClientCertVerifier>,
}

impl std::fmt::Debug for ActiveClientValidation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActiveClientValidation")
            .field("digest", &self.digest)
            .finish_non_exhaustive()
    }
}

/// Shared handle holding the currently active client-CA digest and verifier
/// (`None` when inbound client certificate validation is disabled).
pub(crate) type ActiveValidation = Arc<ArcSwap<Option<ActiveClientValidation>>>;

/// Creates an [`ActiveValidation`] initialized with `validation`.
pub(crate) fn active_validation(validation: Option<ActiveClientValidation>) -> ActiveValidation {
    Arc::new(ArcSwap::from_pointee(validation))
}

/// BLAKE3 digest over the inbound client CA PEM bundles alone (`None` when no
/// client CAs are configured). Used to detect client-CA rotations separately
/// from server cert/key rotations so existing keep-alive connections are only
/// re-verified when client trust roots change.
pub(crate) fn client_ca_digest(client_ca_pems: &[Vec<u8>]) -> Option<[u8; 32]> {
    if client_ca_pems.is_empty() {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(client_ca_pems.len() as u64).to_le_bytes());
    for ca in client_ca_pems {
        hasher.update(&(ca.len() as u64).to_le_bytes());
        hasher.update(ca);
    }
    Some(*hasher.finalize().as_bytes())
}

/// Listener-facing TLS runtime state passed to HTTP listeners.
#[derive(Clone)]
pub(crate) struct ListenerTlsState {
    pub(crate) rustls_config: RustlsConfig,
    pub(crate) active_validation: ActiveValidation,
    pub(crate) client_auth: Option<TlsClientAuthMode>,
}

/// Startup TLS runtime state built from [`RouterConfig`].
pub(crate) struct PreparedServerTls {
    pub(crate) listener: ListenerTlsState,
    pub(crate) reloader: Option<Arc<TlsReloader>>,
}

/// Builds the startup [`RustlsConfig`] and optional [`TlsReloader`] from
/// [`RouterConfig`]. Returns `Ok(None)` when server TLS is not configured.
pub(crate) fn build_rustls_config_from_router(
    config: &RouterConfig,
) -> Result<Option<PreparedServerTls>, String> {
    match (&config.server_cert, &config.server_key) {
        (Some(cert), Some(key)) => {
            let client_auth = config.effective_server_client_auth();
            let client_ca_certs = config.server_client_ca_certs();
            let client_ca_paths = config.server_client_ca_paths();
            let BuiltServerConfig {
                config: server_config,
                verifier,
            } = build_server_config(cert, key, client_ca_certs, client_auth)?;
            let rustls_config = RustlsConfig::from_config(server_config);
            let initial_validation = match (client_ca_digest(client_ca_certs), verifier) {
                (Some(digest), Some(verifier)) => Some(ActiveClientValidation { digest, verifier }),
                _ => None,
            };
            let validation = active_validation(initial_validation);
            let reloader = match (config.server_cert_path.as_deref(), &config.server_key_path) {
                (Some(cert_path), Some(key_path))
                    if client_ca_paths.len() == client_ca_certs.len() =>
                {
                    let files = TlsFiles {
                        cert: PathBuf::from(cert_path),
                        key: PathBuf::from(key_path),
                        client_cas: client_ca_paths.iter().map(PathBuf::from).collect(),
                    };
                    let digest = bundle_digest(cert, key, client_ca_certs);
                    Some(Arc::new(TlsReloader::new(
                        files,
                        client_auth,
                        rustls_config.clone(),
                        Arc::clone(&validation),
                        digest,
                    )))
                }
                _ => None,
            };
            Ok(Some(PreparedServerTls {
                listener: ListenerTlsState {
                    rustls_config,
                    active_validation: validation,
                    client_auth,
                },
                reloader,
            }))
        }
        (None, None) => Ok(None),
        _ => Err("Both --tls-cert-path and --tls-key-path must be specified together".to_string()),
    }
}

/// Bounded fallback deadline for force-closing a stale HTTPS connection after
/// initiating protocol-level graceful shutdown (`GOAWAY` on HTTP/2, keep-alive
/// disable on HTTP/1.x), so a stalled or zero-window peer cannot hold the
/// connection open indefinitely.
const STALE_CONN_DRAIN_DEADLINE: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShutdownSignal {
    Running,
    Graceful(Option<Duration>),
    Immediate,
}

/// Lifecycle control handle for a classic HTTPS listener served by
/// [`prepare_https_listener`].
#[derive(Clone)]
pub(crate) struct HttpsListenerHandle {
    tx: watch::Sender<ShutdownSignal>,
    active_connections: Arc<AtomicUsize>,
}

impl HttpsListenerHandle {
    pub(crate) fn new() -> Self {
        let (tx, _rx) = watch::channel(ShutdownSignal::Running);
        Self {
            tx,
            active_connections: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(crate) fn graceful_shutdown(&self, timeout: Option<Duration>) {
        self.tx.send_if_modified(|state| {
            if *state == ShutdownSignal::Running {
                *state = ShutdownSignal::Graceful(timeout);
                true
            } else {
                false
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn shutdown(&self) {
        self.tx.send_if_modified(|state| {
            if *state == ShutdownSignal::Immediate {
                false
            } else {
                *state = ShutdownSignal::Immediate;
                true
            }
        });
    }

    #[cfg(test)]
    pub(crate) fn active_connections(&self) -> usize {
        self.active_connections.load(Ordering::Acquire)
    }

    fn subscribe(&self) -> watch::Receiver<ShutdownSignal> {
        self.tx.subscribe()
    }
}

struct ConnectionCounterGuard(Arc<AtomicUsize>);

impl ConnectionCounterGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for ConnectionCounterGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

async fn wait_graceful_or_immediate(rx: &mut watch::Receiver<ShutdownSignal>) -> ShutdownSignal {
    if rx
        .wait_for(|state| *state != ShutdownSignal::Running)
        .await
        .is_ok()
    {
        *rx.borrow()
    } else {
        ShutdownSignal::Immediate
    }
}

async fn wait_immediate(rx: &mut watch::Receiver<ShutdownSignal>) {
    if rx
        .wait_for(|state| *state == ShutdownSignal::Immediate)
        .await
        .is_err()
    {
        pending::<()>().await;
    }
}

async fn wait_stale(rx: &mut watch::Receiver<bool>) {
    if rx.wait_for(|stale| *stale).await.is_err() {
        pending::<()>().await;
    }
}

/// Parameters for starting a classic HTTPS listener via
/// [`prepare_https_listener`].
pub(crate) struct HttpsListenerParams {
    pub(crate) tcp_listener: std::net::TcpListener,
    pub(crate) local_addr: SocketAddr,
    pub(crate) router: Router,
    pub(crate) tls_state: ListenerTlsState,
    pub(crate) timeouts: ConnectionTimeouts,
    pub(crate) listener: BoundedListener,
    pub(crate) max_connections: usize,
    pub(crate) handle: HttpsListenerHandle,
}

struct ReadyHttpsListener {
    tcp_listener: TokioTcpListener,
    local_addr: SocketAddr,
    router: Router,
    tls_state: ListenerTlsState,
    timeouts: ConnectionTimeouts,
    listener: BoundedListener,
    max_connections: usize,
    shutdown_rx: watch::Receiver<ShutdownSignal>,
    active_connections: Arc<AtomicUsize>,
}

/// Prepares a classic HTTPS listener backed by `hyper_util::server::conn::auto`
/// so each connection can initiate protocol-level graceful shutdown (`GOAWAY`
/// on HTTP/2, keep-alive disable on HTTP/1.x) when [`ClientCertIdentityService`]
/// detects a revoked or missing client certificate after a client-CA reload,
/// bounded by [`STALE_CONN_DRAIN_DEADLINE`].
pub(crate) fn prepare_https_listener(
    params: HttpsListenerParams,
) -> io::Result<impl Future<Output = io::Result<()>> + Send> {
    let HttpsListenerParams {
        tcp_listener,
        local_addr,
        router,
        tls_state,
        timeouts,
        listener,
        max_connections,
        handle,
    } = params;
    tcp_listener.set_nonblocking(true)?;
    let tcp_listener = TokioTcpListener::from_std(tcp_listener)?;
    let shutdown_rx = handle.subscribe();
    let active_connections = Arc::clone(&handle.active_connections);
    drop(handle);
    let ready = ReadyHttpsListener {
        tcp_listener,
        local_addr,
        router,
        tls_state,
        timeouts,
        listener,
        max_connections,
        shutdown_rx,
        active_connections,
    };
    Ok(async move {
        serve_https_listener(ready).await;
        Ok(())
    })
}

async fn serve_https_listener(params: ReadyHttpsListener) {
    let ReadyHttpsListener {
        tcp_listener,
        local_addr,
        router,
        tls_state,
        timeouts,
        listener,
        max_connections,
        mut shutdown_rx,
        active_connections,
    } = params;

    let acceptor = ConnectionLimitAcceptor::new(
        crate::server::tls_acceptor(RustlsAcceptor::new(tls_state.rustls_config), timeouts),
        listener,
        max_connections,
    );
    let mut http_builder = AutoHttpBuilder::new(TokioExecutor::new());
    http_builder
        .http1()
        .timer(TokioTimer::new())
        .header_read_timeout(None);
    http_builder.http2().timer(TokioTimer::new());

    let mut connections: JoinSet<()> = JoinSet::new();
    let exit_signal = loop {
        while connections.try_join_next().is_some() {}
        tokio::select! {
            biased;
            signal = wait_graceful_or_immediate(&mut shutdown_rx) => break signal,
            accepted = tcp_listener.accept() => {
                let (tcp_stream, remote_addr) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        warn!(%local_addr, error = %err, "HTTPS listener accept error");
                        time::sleep(Duration::from_millis(50)).await;
                        continue;
                    }
                };
                let acceptor = acceptor.clone();
                let http_builder = http_builder.clone();
                let active_validation = Arc::clone(&tls_state.active_validation);
                let client_auth = tls_state.client_auth;
                let mut conn_shutdown_rx = shutdown_rx.clone();
                let counter = Arc::clone(&active_connections);
                let (stale_tx, mut stale_rx) = watch::channel(false);
                let svc = ClientCertIdentityService::new(
                    router.clone().layer(Extension(ConnectInfo(remote_addr))),
                    active_validation,
                    client_auth,
                    stale_tx,
                );
                connections.spawn(async move {
                    let _conn_guard = ConnectionCounterGuard::new(counter);
                    let accepted = tokio::select! {
                        biased;
                        _ = wait_graceful_or_immediate(&mut conn_shutdown_rx) => return,
                        res = acceptor.accept(tcp_stream, svc) => res,
                    };
                    let Ok((stream, service)) = accepted else {
                        return;
                    };
                    let io = TokioIo::new(stream);
                    let hyper_svc = TowerToHyperService::new(service);
                    let mut conn = pin!(http_builder.serve_connection_with_upgrades(io, hyper_svc));
                    tokio::select! {
                        biased;
                        _ = &mut conn => {}
                        signal = wait_graceful_or_immediate(&mut conn_shutdown_rx) => {
                            if matches!(signal, ShutdownSignal::Graceful(_)) {
                                conn.as_mut().graceful_shutdown();
                                tokio::select! {
                                    biased;
                                    _ = &mut conn => {}
                                    () = wait_immediate(&mut conn_shutdown_rx) => {}
                                }
                            }
                        }
                        () = wait_stale(&mut stale_rx) => {
                            conn.as_mut().graceful_shutdown();
                            tokio::select! {
                                biased;
                                _ = &mut conn => {}
                                () = wait_immediate(&mut conn_shutdown_rx) => {}
                                () = time::sleep(STALE_CONN_DRAIN_DEADLINE) => {}
                            }
                        }
                    }
                });
            }
        }
    };

    drop(tcp_listener);

    match exit_signal {
        ShutdownSignal::Graceful(timeout) => {
            let drain_all = async { while connections.join_next().await.is_some() {} };
            match timeout {
                Some(limit) => {
                    tokio::select! {
                        biased;
                        () = drain_all => {}
                        () = wait_immediate(&mut shutdown_rx) => {
                            connections.abort_all();
                            while connections.join_next().await.is_some() {}
                        }
                        () = time::sleep(limit) => {
                            connections.abort_all();
                            while connections.join_next().await.is_some() {}
                        }
                    }
                }
                None => {
                    tokio::select! {
                        biased;
                        () = drain_all => {}
                        () = wait_immediate(&mut shutdown_rx) => {
                            connections.abort_all();
                            while connections.join_next().await.is_some() {}
                        }
                    }
                }
            }
        }
        ShutdownSignal::Immediate | ShutdownSignal::Running => {
            connections.abort_all();
            while connections.join_next().await.is_some() {}
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VerificationCacheEntry {
    digest: [u8; 32],
    valid: bool,
}

type VerificationCache = Arc<ArcSwap<Option<VerificationCacheEntry>>>;

/// Per-connection Tower service injected inside `axum_server::tls::TlsService`.
/// Parses the leaf peer certificate from [`TlsInfo`] at most once per TLS
/// connection, inserts [`ClientCertIdentity`] into each request's extensions,
/// and re-verifies the peer chain once per client-CA digest change so add-only
/// CA rotations (`[A] -> [A, B]`) preserve valid connections while revoked CAs
/// (`[A, B] -> [B]`) fail closed with `421 Misdirected Request` and initiate
/// protocol-level graceful shutdown (`GOAWAY` on HTTP/2, `Connection: close`
/// and keep-alive disable on HTTP/1.x) bounded by [`STALE_CONN_DRAIN_DEADLINE`].
#[derive(Clone, Debug)]
struct ClientCertIdentityService<S> {
    inner: S,
    cached: Arc<OnceLock<Option<ClientCertIdentity>>>,
    verified_for: VerificationCache,
    active_validation: ActiveValidation,
    client_auth: Option<TlsClientAuthMode>,
    stale_drain: watch::Sender<bool>,
}

impl<S> ClientCertIdentityService<S> {
    fn new(
        inner: S,
        active_validation: ActiveValidation,
        client_auth: Option<TlsClientAuthMode>,
        stale_drain: watch::Sender<bool>,
    ) -> Self {
        Self {
            inner,
            cached: Arc::new(OnceLock::new()),
            verified_for: Arc::new(ArcSwap::from_pointee(None)),
            active_validation,
            client_auth,
            stale_drain,
        }
    }
}

fn verify_peer_against_active(
    tls_info: Option<&Arc<TlsInfo>>,
    identity: Option<&ClientCertIdentity>,
    active: &ActiveClientValidation,
    client_auth: Option<TlsClientAuthMode>,
) -> bool {
    let peer_certs = tls_info.map_or(&[][..], |info| info.peer_certificates.as_slice());
    let Some((leaf, intermediates)) = peer_certs.split_first() else {
        // No client certificate presented on this TLS connection:
        // permitted only under `Optional` mode, rejected under `Required`.
        return matches!(client_auth, Some(TlsClientAuthMode::Optional));
    };
    if identity.is_none() {
        return false;
    }
    let leaf_der = CertificateDer::from(leaf.as_slice());
    let intermediate_ders: Vec<CertificateDer<'_>> = intermediates
        .iter()
        .map(|der| CertificateDer::from(der.as_slice()))
        .collect();
    active
        .verifier
        .verify_client_cert(&leaf_der, &intermediate_ders, UnixTime::now())
        .is_ok()
}

impl<S, B> Service<http::Request<B>> for ClientCertIdentityService<S>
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
        let identity = self.cached.get_or_init(|| {
            req.extensions()
                .get::<Arc<TlsInfo>>()
                .and_then(|info| info.peer_certificates.first())
                .and_then(|der| ClientCertIdentity::from_der(der))
        });

        let validation_guard = self.active_validation.load();
        if let Some(active) = (**validation_guard).as_ref() {
            let ok = match **self.verified_for.load() {
                Some(entry) if entry.digest == active.digest => entry.valid,
                _ => {
                    let valid = verify_peer_against_active(
                        req.extensions().get::<Arc<TlsInfo>>(),
                        identity.as_ref(),
                        active,
                        self.client_auth,
                    );
                    self.verified_for
                        .store(Arc::new(Some(VerificationCacheEntry {
                            digest: active.digest,
                            valid,
                        })));
                    valid
                }
            };
            if !ok {
                let mut response = (
                    StatusCode::MISDIRECTED_REQUEST,
                    "client certificate trust bundle rotated; reconnect required",
                )
                    .into_response();
                if req.version() < Version::HTTP_2 {
                    response
                        .headers_mut()
                        .insert(CONNECTION, HeaderValue::from_static("close"));
                }
                let _ = self.stale_drain.send(true);
                return Either::Left(ready(Ok(response)));
            }
        }

        if let Some(identity) = identity {
            req.extensions_mut().insert(identity.clone());
        }
        Either::Right(self.inner.call(req))
    }
}

/// The server TLS files watched under `--secrets-auto-reload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsFiles {
    /// Server certificate PEM file (`--tls-cert-path`).
    pub cert: PathBuf,
    /// Server private key PEM file (`--tls-key-path`).
    pub key: PathBuf,
    /// Inbound client CA PEM files (`--tls-client-ca-paths`).
    pub client_cas: Vec<PathBuf>,
}

impl TlsFiles {
    /// Total number of watched TLS files.
    pub fn count(&self) -> usize {
        2 + self.client_cas.len()
    }

    /// Setting names represented by this watch, for startup logging.
    pub fn names(&self) -> Vec<&'static str> {
        let mut names = vec!["tls-cert-path", "tls-key-path"];
        if !self.client_cas.is_empty() {
            names.push("tls-client-ca-paths");
        }
        names
    }

    /// Groups watched file names by their parent directory for [`DirectoryWatch`].
    fn by_directory(&self) -> BTreeMap<PathBuf, Vec<OsString>> {
        let mut dirs: BTreeMap<PathBuf, Vec<OsString>> = BTreeMap::new();
        let all_paths = [&self.cert, &self.key]
            .into_iter()
            .chain(self.client_cas.iter());
        for path in all_paths {
            if let Some(name) = path.file_name() {
                let entry = dirs.entry(directory_of(path).to_path_buf()).or_default();
                let os_name = name.to_os_string();
                if !entry.contains(&os_name) {
                    entry.push(os_name);
                }
            }
        }
        dirs
    }
}

/// Hot-reloads the server TLS certificate, private key, and optional inbound
/// client CA bundle into a running [`RustlsConfig`] without rebinding.
///
/// Any read, parse, or cert/key mismatch error fails closed: the previously
/// active [`RustlsConfig`] remains untouched.
pub struct TlsReloader {
    files: TlsFiles,
    client_auth: Option<TlsClientAuthMode>,
    rustls_config: RustlsConfig,
    active_validation: ActiveValidation,
    last_digest: Mutex<[u8; 32]>,
    turn: Mutex<()>,
}

impl TlsReloader {
    /// Creates a new reloader bound to `rustls_config` and `active_validation`.
    pub(crate) fn new(
        files: TlsFiles,
        client_auth: Option<TlsClientAuthMode>,
        rustls_config: RustlsConfig,
        active_validation: ActiveValidation,
        initial_digest: [u8; 32],
    ) -> Self {
        Self {
            files,
            client_auth,
            rustls_config,
            active_validation,
            last_digest: Mutex::new(initial_digest),
            turn: Mutex::new(()),
        }
    }

    /// The TLS files this reloader watches.
    pub fn files(&self) -> &TlsFiles {
        &self.files
    }

    /// Re-reads the server cert, private key, and client CA files from disk
    /// and swaps the active [`RustlsConfig`] if their contents changed.
    ///
    /// Returns `Ok(true)` if a new configuration was swapped in, `Ok(false)`
    /// if the file contents were unchanged, or `Err(reason)` if reading or
    /// parsing failed (leaving the previous configuration active).
    pub fn reload(&self) -> Result<bool, String> {
        let _turn = self.turn.lock();
        let cert_pem = std::fs::read(&self.files.cert).map_err(|e| {
            format!(
                "Failed to read server certificate from {}: {e}",
                self.files.cert.display()
            )
        })?;
        let key_pem = std::fs::read(&self.files.key).map_err(|e| {
            format!(
                "Failed to read server key from {}: {e}",
                self.files.key.display()
            )
        })?;
        let mut client_ca_pems = Vec::with_capacity(self.files.client_cas.len());
        for ca_path in &self.files.client_cas {
            let ca_pem = std::fs::read(ca_path).map_err(|e| {
                format!(
                    "Failed to read client CA certificate from {}: {e}",
                    ca_path.display()
                )
            })?;
            client_ca_pems.push(ca_pem);
        }

        let new_digest = bundle_digest(&cert_pem, &key_pem, &client_ca_pems);
        {
            let current = self.last_digest.lock();
            if *current == new_digest {
                return Ok(false);
            }
        }

        let BuiltServerConfig {
            config: new_config,
            verifier: new_verifier,
        } = build_server_config(&cert_pem, &key_pem, &client_ca_pems, self.client_auth)?;
        // Publish `active_validation` BEFORE reloading `rustls_config`:
        // - Add-only (`[A] -> [A, B]`): new `B` clients cannot complete a TLS
        //   handshake until `rustls_config` swaps, by which time
        //   `active_validation` already trusts `B` (preventing spurious 421s).
        // - Removal (`[A, B] -> [B]`) or swap (`[A] -> [B]`): every request
        //   from an `A` client is immediately rejected against `[B]` even if
        //   its handshake raced before `rustls_config` swapped.
        let new_ca_digest = client_ca_digest(&client_ca_pems);
        let current_ca_digest = (**self.active_validation.load()).as_ref().map(|v| v.digest);
        if current_ca_digest != new_ca_digest {
            let next = match (new_ca_digest, new_verifier) {
                (Some(digest), Some(verifier)) => Some(ActiveClientValidation { digest, verifier }),
                _ => None,
            };
            self.active_validation.store(Arc::new(next));
        }
        self.rustls_config.reload_from_config(new_config);
        *self.last_digest.lock() = new_digest;
        Ok(true)
    }
}

/// Runs one TLS reload off the async executor threads and logs its outcome.
pub(crate) async fn reload_logged(reloader: Arc<TlsReloader>) -> Option<Result<bool, String>> {
    let span = tracing::Span::current();
    let files = reloader.files().count();
    let reloaded = task::spawn_blocking(move || {
        span.in_scope(|| {
            let outcome = reloader.reload();
            match &outcome {
                Ok(true) => info!(
                    files,
                    "TLS certificates and client CAs were reloaded from their files"
                ),
                Ok(false) => {}
                Err(error) => {
                    warn!(%error, "TLS reload failed; keeping active TLS configuration");
                }
            }
            outcome
        })
    })
    .await;
    match reloaded {
        Ok(outcome) => Some(outcome),
        Err(error) => {
            error!(%error, "TLS reload task did not complete");
            None
        }
    }
}

/// Starts watching the server TLS files under `--secrets-auto-reload`.
///
/// Mirrors [`crate::secrets::start_auto_reload`]: watches each file's parent
/// directory (handling atomic renames and Kubernetes `..data` symlink swaps),
/// settles event bursts, recovers if a watched directory is removed and
/// recreated, and fails startup if a directory cannot be watched.
pub fn start_auto_reload(reloader: Arc<TlsReloader>) -> notify::Result<task::JoinHandle<()>> {
    let (wake, woken) = mpsc::channel(1);
    let mut watches = Vec::new();
    for (dir, names) in reloader.files.by_directory() {
        let watch = DirectoryWatch::start(&dir, names.clone(), wake.clone())
            .map_err(|error| watch_refused(&dir, error))?;
        watches.push(Watched {
            dir,
            names,
            watch: Some(watch),
        });
    }
    info!(
        files = reloader.files.count(),
        directories = watches.len(),
        "watching TLS files; a change reloads the TLS configuration"
    );
    // Catch any rotation between the startup read and starting the watch.
    let _ = wake.try_send(());
    #[expect(
        clippy::disallowed_methods,
        reason = "the TLS file watch runs for the lifetime of the server"
    )]
    let handle = task::spawn(watch_loop(reloader, wake, woken, watches));
    Ok(handle)
}

struct Watched {
    dir: PathBuf,
    names: Vec<OsString>,
    watch: Option<DirectoryWatch>,
}

async fn watch_loop(
    reloader: Arc<TlsReloader>,
    wake: mpsc::Sender<()>,
    mut woken: mpsc::Receiver<()>,
    mut watches: Vec<Watched>,
) {
    let mut rewatch = time::interval(REWATCH);
    rewatch.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            Some(()) = woken.recv() => {
                settle(&mut woken).await;
                for watched in &mut watches {
                    if watched.watch.as_ref().is_some_and(DirectoryWatch::is_lost) {
                        warn!(
                            directory = %watched.dir.display(),
                            "the TLS files' directory was removed or moved; watching it again once it exists"
                        );
                        watched.watch = None;
                    }
                }
                let _ = reload_logged(Arc::clone(&reloader)).await;
            }
            _ = rewatch.tick(), if watches.iter().any(|watched| watched.watch.is_none()) => {
                for watched in &mut watches {
                    if watched.watch.is_some() {
                        continue;
                    }
                    if let Ok(watch) = DirectoryWatch::start(&watched.dir, watched.names.clone(), wake.clone()) {
                        info!(directory = %watched.dir.display(), "watching the TLS files' directory again");
                        watched.watch = Some(watch);
                        let _ = wake.try_send(());
                    }
                }
            }
        }
    }
}

/// The permission bits of a private key file at `path` when more of the
/// system than its owner can read or write it (`Some(0o644)` for a 0644
/// file); `None` when the file is private enough, cannot be read (the loader
/// reports that), or the platform has no Unix modes. A file the gateway owns
/// is private only without group and other bits; a file another user owns
/// (a secret volume with a group, a `root:ssl-cert` key) may be readable by
/// the gateway's group, since that is how the gateway reads it at all, but
/// not writable by it and not open to others (see [`shared_mode`]).
fn shared_private_key_mode(path: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let metadata = std::fs::metadata(path).ok()?;
        let owned = metadata.uid() == rustix::process::geteuid().as_raw();
        shared_mode(metadata.permissions().mode() & 0o777, owned)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Whether `mode` leaves a private key file open to more than its owner:
/// any group or other bit on a file the gateway owns (`owned`), group write
/// or any other bit on a file another user owns (group read is how the
/// gateway reads such a file). Answers the mode when it does.
#[cfg_attr(not(unix), expect(dead_code, reason = "only used on Unix"))]
fn shared_mode(mode: u32, owned: bool) -> Option<u32> {
    let shared = if owned { 0o077 } else { 0o027 };
    (mode & shared != 0).then_some(mode)
}

/// One WARN when the private key file at `path` (the value of `flag`) is
/// readable or writable by more than its owner (see
/// [`shared_private_key_mode`]). The gateway still starts: a secret manager
/// may tighten the mode after the file lands, and the operator decides. The
/// line names the file and its mode, never its content.
pub(crate) fn warn_if_private_key_is_shared(path: &Path, flag: &str) {
    if let Some(mode) = shared_private_key_mode(path) {
        warn!(
            path = %path.display(),
            flag,
            "the TLS private key file is readable or writable by its group or by others (mode {mode:04o}); expected 0600 or 0400 (0640 when another user owns the file)"
        );
    }
}

#[cfg(test)]
#[path = "../../tests/unit/server/tls/tests.rs"]
mod tests;
