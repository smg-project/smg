//! TLS for the servicer's gRPC listener: with [`ServicerConfig::tls`](crate::ServicerConfig::tls)
//! set, each accepted connection finishes a TLS handshake before tonic serves it. The `/metrics`
//! listener stays plain.

use std::{
    collections::VecDeque,
    fmt, io,
    net::SocketAddr,
    pin::Pin,
    sync::Arc,
    task::{ready, Context, Poll},
    time::Duration,
};

use futures::{
    future::{AbortHandle, Abortable},
    stream::{self, FuturesUnordered},
    FutureExt, Stream, StreamExt,
};
use rustls::{
    crypto::{ring, CryptoProvider},
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
    server::{NoServerSessionStorage, WebPkiClientVerifier},
    version::{TLS12, TLS13},
    RootCertStore, ServerConfig,
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tokio_rustls::{server::TlsStream, TlsAcceptor};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::server::{Connected, TcpConnectInfo};
use tracing::debug;

use crate::{servicer::set_nodelay, ServicerError};

const ALPN_H2: &[u8] = b"h2";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_HANDSHAKES: usize = 256;

/// TLS and optional mTLS settings for the servicer's gRPC listener.
#[derive(Clone)]
pub struct ServicerTlsConfig {
    acceptor: TlsAcceptor,
    handshake_timeout: Duration,
    /// With that many in flight, a new connection takes the place of the oldest.
    max_handshakes: usize,
}

impl fmt::Debug for ServicerTlsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ServicerTlsConfig")
    }
}

impl ServicerTlsConfig {
    /// Build from a combined certificate chain + private key PEM. With `client_ca_pems`, a client
    /// certificate that chains to one of the bundles is required, and an empty list is refused.
    pub fn from_pem(
        identity: &[u8],
        client_ca_pems: Option<&[Vec<u8>]>,
    ) -> Result<Self, ServicerError> {
        let invalid = |reason: String| ServicerError::InvalidConfig(format!("tls: {reason}"));
        // Never echo PEM parser errors: they can quote private-key bytes.
        let malformed = || invalid("malformed identity PEM".into());
        validate_pem_framing(identity).map_err(|_| malformed())?;
        let certs: Vec<_> = CertificateDer::pem_slice_iter(identity)
            .collect::<Result<_, _>>()
            .map_err(|_| malformed())?;
        let mut keys = PrivateKeyDer::pem_slice_iter(identity);
        let key = keys.next().transpose().map_err(|_| malformed())?;
        let Some(key) = key.filter(|_| !certs.is_empty() && keys.next().is_none()) else {
            return Err(invalid(
                "identity must hold cert(s) and one private key".into(),
            ));
        };
        let provider = CryptoProvider::get_default()
            .cloned()
            .unwrap_or_else(|| Arc::new(ring::default_provider()));
        let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&TLS13, &TLS12])
            .map_err(|error| invalid(error.to_string()))?;
        let builder = if let Some(pems) = client_ca_pems {
            if pems.is_empty() {
                return Err(invalid("client auth needs a CA bundle".into()));
            }
            let mut roots = RootCertStore::empty();
            for (i, pem) in pems.iter().enumerate() {
                validate_pem_framing(pem)
                    .map_err(|reason| invalid(format!("client CA bundle #{i}: {reason}")))?;
                let mut bundle = CertificateDer::pem_slice_iter(pem).peekable();
                if bundle.peek().is_none() {
                    return Err(invalid(format!(
                        "client CA bundle #{i} has no certificates"
                    )));
                }
                for cert in bundle {
                    let cert =
                        cert.map_err(|_| invalid(format!("malformed client CA cert #{i}")))?;
                    roots
                        .add(cert)
                        .map_err(|error| invalid(format!("client CA cert #{i}: {error}")))?;
                }
            }
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|error| invalid(error.to_string()))?;
            builder.with_client_cert_verifier(verifier)
        } else {
            builder.with_no_client_auth()
        };
        let mut config = builder
            .with_single_cert(certs, key)
            .map_err(|error| invalid(format!("identity: {error}")))?;
        if client_ca_pems.is_some() {
            // A resumed session is not checked against the client CAs again.
            config.session_storage = Arc::new(NoServerSessionStorage {});
        }
        Ok(Self::from_server_config(config))
    }

    /// Wrap a prebuilt `rustls::ServerConfig`, enforcing HTTP/2 ALPN (`h2`). Session resumption
    /// stays as `config` has it: a resumed session does not reach its client verifier again.
    pub fn from_server_config(mut config: ServerConfig) -> Self {
        config.alpn_protocols = vec![ALPN_H2.to_vec()];
        Self {
            acceptor: TlsAcceptor::from(Arc::new(config)),
            handshake_timeout: HANDSHAKE_TIMEOUT,
            max_handshakes: MAX_HANDSHAKES,
        }
    }

    /// The listener's connections once their handshake passed. One whose handshake fails or
    /// outlasts the timeout is dropped with a log line. Accepting never waits for a handshake:
    /// at the bound the oldest one in flight is dropped, so clients that stall shut nobody out.
    pub(crate) fn incoming(
        self,
        listener: TcpListener,
    ) -> impl Stream<Item = io::Result<TlsIo>> + Send + 'static {
        let mut listener = TcpListenerStream::new(listener);
        let mut handshakes = FuturesUnordered::new();
        // Oldest first, each under the number it was accepted as.
        let mut in_flight: VecDeque<(u64, Option<SocketAddr>, AbortHandle)> = VecDeque::new();
        let mut accepted = 0_u64;
        stream::poll_fn(move |cx| loop {
            if let Poll::Ready(Some((id, admitted))) = handshakes.poll_next_unpin(cx) {
                in_flight.retain(|(other, _, _)| *other != id);
                match admitted {
                    Some(io) => return Poll::Ready(Some(Ok(io))),
                    None => continue,
                }
            }
            let tcp = match ready!(listener.poll_next_unpin(cx)) {
                Some(Ok(tcp)) => tcp,
                Some(Err(error)) => return Poll::Ready(Some(Err(error))),
                None => return Poll::Ready(None),
            };
            if in_flight.len() >= self.max_handshakes {
                if let Some((_, peer, oldest)) = in_flight.pop_front() {
                    debug!(?peer, "TLS handshake dropped for a newer connection");
                    oldest.abort();
                }
            }
            let (handle, registration) = AbortHandle::new_pair();
            let (tls, id, peer) = (self.clone(), accepted, tcp.peer_addr().ok());
            accepted += 1;
            in_flight.push_back((id, peer, handle));
            let handshake = Abortable::new(async move { tls.admit(tcp, peer).await }, registration);
            handshakes.push(handshake.map(move |admitted| (id, admitted.ok().flatten())));
        })
    }

    async fn admit(&self, tcp: TcpStream, peer: Option<SocketAddr>) -> Option<TlsIo> {
        set_nodelay(&tcp);
        let stream = match timeout(self.handshake_timeout, self.acceptor.accept(tcp)).await {
            Ok(Ok(stream)) => stream,
            Ok(Err(error)) => {
                debug!(?peer, %error, "TLS handshake failed");
                return None;
            }
            Err(_) => {
                debug!(?peer, "TLS handshake timed out");
                return None;
            }
        };
        if stream.get_ref().1.alpn_protocol() != Some(ALPN_H2) {
            debug!(?peer, "client that agreed on no ALPN h2 dropped");
            return None;
        }
        Some(TlsIo(stream))
    }
}

/// The framing rules of `GrpcTlsConfig::from_pem`. The parser alone skips a block whose boundary
/// line is indented or shares its line, and the listener would start with fewer certificates.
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

/// A connection past its TLS handshake, as tonic serves it.
pub(crate) struct TlsIo(TlsStream<TcpStream>);

impl Connected for TlsIo {
    type ConnectInfo = TcpConnectInfo;

    fn connect_info(&self) -> TcpConnectInfo {
        self.0.get_ref().0.connect_info()
    }
}

impl AsyncRead for TlsIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for TlsIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.0.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

#[cfg(test)]
#[path = "../tests/unit/tls/tests.rs"]
mod tests;
