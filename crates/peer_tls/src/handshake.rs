//! The two ends of a connection under the rules: the dialer and the
//! acceptor. Both speak TLS 1.3 only, resume no session, present this
//! side's certificate, and check the peer's by the rule.

use std::{
    io,
    net::{IpAddr, Ipv4Addr},
    sync::Arc,
};

use rustls::{
    client::Resumption,
    pki_types::{CertificateDer, ServerName},
    server::NoServerSessionStorage,
    sign::CertifiedKey,
    version::TLS13,
    ClientConfig, ServerConfig,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_rustls::{client, server, TlsAcceptor, TlsConnector};

use crate::{
    live::Live,
    name::Names,
    rule::{PeerSide, Refusal},
    trust::{Inner, LoadError},
    verify::{refused, Identity, Rule, Verifier},
};

/// The name a dial hands rustls. The rule asks for no host name and the
/// dial sends none, so it is an address that names nobody.
fn no_name() -> ServerName<'static> {
    ServerName::IpAddress(IpAddr::V4(Ipv4Addr::UNSPECIFIED).into())
}

fn protocols(alpn: &[&[u8]]) -> Vec<Vec<u8>> {
    alpn.iter().map(|protocol| protocol.to_vec()).collect()
}

fn configuration(error: rustls::Error) -> LoadError {
    LoadError::Configuration(error.to_string())
}

/// A refusal met after the handshake, as the error a refusal inside it is.
fn refused_io(refusal: Refusal) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, refused(refusal))
}

/// Dials under the rules.
#[derive(Clone, Debug)]
pub struct Connector {
    config: Arc<ClientConfig>,
    rule: Arc<Rule>,
}

impl Connector {
    pub(crate) fn new(trust: Arc<Inner>, names: Names, alpn: &[&[u8]]) -> Result<Self, LoadError> {
        let rule = Arc::new(Rule {
            trust: Arc::clone(&trust),
            side: PeerSide::Server,
            names,
        });
        let mut config = ClientConfig::builder_with_provider(Arc::clone(&trust.provider))
            .with_protocol_versions(&[&TLS13])
            .map_err(configuration)?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(Verifier(Arc::clone(&rule))))
            .with_client_cert_resolver(Arc::new(Identity(trust)));
        config.resumption = Resumption::disabled();
        config.enable_sni = false;
        config.alpn_protocols = protocols(alpn);
        Ok(Self {
            config: Arc::new(config),
            rule,
        })
    }

    /// The configuration, for a caller that runs the handshake itself. Such
    /// a caller lists the connection with [`Connector::list`].
    pub fn config(&self) -> Arc<ClientConfig> {
        Arc::clone(&self.config)
    }

    /// The TLS handshake over `io`, as the side that dialed. The connection
    /// is on the list of live connections for as long as the [`Live`] is
    /// held. [`refusal_of`](crate::refusal_of) reads the reason of an error
    /// that is this side's refusal of the peer.
    ///
    /// While this side's files do not read, the dial is refused before a
    /// byte of the handshake is sent ([`Refusal::Unreadable`]).
    pub async fn connect<IO>(&self, io: IO) -> io::Result<(client::TlsStream<IO>, Live)>
    where
        IO: AsyncRead + AsyncWrite + Unpin,
    {
        // Read before the handshake: should the files change under it,
        // the connection is listed as one that presented the older
        // certificate, and is retired at once whichever it presented.
        let presented = self.presented().map_err(refused_io)?;
        let stream = TlsConnector::from(self.config())
            .connect(no_name(), io)
            .await?;
        let chain = stream.get_ref().1.peer_certificates().unwrap_or_default();
        let live = Live::list(Arc::clone(&self.rule), chain, presented).map_err(refused_io)?;
        Ok((stream, live))
    }

    /// Lists a connection whose handshake passed, by its peer's chain (the
    /// peer's certificate first). `Err` when the peer no longer passes.
    ///
    /// The connection is listed as one that presented the certificate this
    /// side holds at the call, so the caller lists it as soon as its
    /// handshake ends.
    pub fn list(&self, chain: &[CertificateDer<'_>]) -> Result<Live, Refusal> {
        let presented = self.presented()?;
        Live::list(Arc::clone(&self.rule), chain, presented)
    }

    /// The certificate a dial of now presents. A side whose files do not
    /// read has none, and dials nobody.
    ///
    /// A dial listed with no certificate would be taken for a connection
    /// this side accepted, which a renewal of its own certificate never
    /// retires. The files can read again while the handshake runs, so the
    /// rule's own refusal of that dial is not enough.
    fn presented(&self) -> Result<Option<Arc<CertifiedKey>>, Refusal> {
        match self.rule.trust.identity() {
            Some(identity) => Ok(Some(identity)),
            None => Err(Refusal::Unreadable),
        }
    }
}

/// Accepts under the rules. A peer with no certificate is refused.
#[derive(Clone, Debug)]
pub struct Acceptor {
    config: Arc<ServerConfig>,
    rule: Arc<Rule>,
}

impl Acceptor {
    pub(crate) fn new(trust: Arc<Inner>, names: Names, alpn: &[&[u8]]) -> Result<Self, LoadError> {
        let rule = Arc::new(Rule {
            trust: Arc::clone(&trust),
            side: PeerSide::Client,
            names,
        });
        let mut config = ServerConfig::builder_with_provider(Arc::clone(&trust.provider))
            .with_protocol_versions(&[&TLS13])
            .map_err(configuration)?
            .with_client_cert_verifier(Arc::new(Verifier(Arc::clone(&rule))))
            .with_cert_resolver(Arc::new(Identity(trust)));
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.send_tls13_tickets = 0;
        config.alpn_protocols = protocols(alpn);
        Ok(Self {
            config: Arc::new(config),
            rule,
        })
    }

    /// The configuration, for a caller that runs the handshake itself. Such
    /// a caller lists the connection with [`Acceptor::list`].
    pub fn config(&self) -> Arc<ServerConfig> {
        Arc::clone(&self.config)
    }

    /// The TLS handshake over `io`, as the side that was dialed. The
    /// connection is on the list of live connections for as long as the
    /// [`Live`] is held. The caller bounds the handshake in time.
    pub async fn accept<IO>(&self, io: IO) -> io::Result<(server::TlsStream<IO>, Live)>
    where
        IO: AsyncRead + AsyncWrite + Unpin,
    {
        let stream = TlsAcceptor::from(self.config()).accept(io).await?;
        let chain = stream.get_ref().1.peer_certificates().unwrap_or_default();
        let live = self.list(chain).map_err(refused_io)?;
        Ok((stream, live))
    }

    /// Lists a connection whose handshake passed, by its peer's chain (the
    /// peer's certificate first). `Err` when the peer no longer passes.
    pub fn list(&self, chain: &[CertificateDer<'_>]) -> Result<Live, Refusal> {
        Live::list(Arc::clone(&self.rule), chain, None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/handshake/tests.rs"]
mod tests;
