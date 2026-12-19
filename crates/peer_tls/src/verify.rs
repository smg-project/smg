//! The rule as rustls asks it: one verifier for the certificate of either
//! side, and the resolver of this side's own certificate. Both read the set
//! in use at each handshake, so a new set needs no new configuration.

use std::{fmt, io, sync::Arc};

use rustls::{
    client::{
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        ResolvesClientCert,
    },
    crypto::{verify_tls12_signature, verify_tls13_signature},
    pki_types::{CertificateDer, ServerName, UnixTime},
    server::{
        danger::{ClientCertVerified, ClientCertVerifier},
        ClientHello, ResolvesServerCert,
    },
    sign::CertifiedKey,
    CertificateError, DigitallySignedStruct, DistinguishedName, OtherError, SignatureScheme,
};
use tracing::debug;

use crate::{
    name::Names,
    rule::{Peer, PeerSide, Refusal},
    trust::Inner,
};

/// The rule of one kind of peer: the set in use, the side the peer is on,
/// and the names it may carry.
pub(crate) struct Rule {
    pub(crate) trust: Arc<Inner>,
    pub(crate) side: PeerSide,
    pub(crate) names: Names,
}

impl fmt::Debug for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rule")
            .field("side", &self.side)
            .field("names", &self.names)
            .finish_non_exhaustive()
    }
}

impl Rule {
    /// Whether a peer with this chain passes at `now`, under the set in use.
    pub(crate) fn admit(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<Peer, Refusal> {
        let set = self.trust.set.load();
        let set = (**set).as_ref().ok_or(Refusal::Unreadable)?;
        let facts = set.checks.check(
            leaf,
            intermediates,
            self.side,
            now,
            self.trust.provider.signature_verification_algorithms.all,
        )?;
        let (uri_name, model) = self
            .names
            .admit(facts.uri_names)
            .ok_or(Refusal::WrongName)?;
        Ok(Peer {
            serial: facts.serial,
            uri_name,
            model,
        })
    }

    /// What refuses a peer whose certificate is out of date, apart from
    /// its dates: a list of the set in use. `None` when neither list does.
    ///
    /// [`Self::admit`] stops at the dates, its first check, and so never
    /// asks the lists of such a certificate. The names are not asked here:
    /// neither they nor the certificate's own changed since the handshake.
    /// Nor is the chain: a root taken away under a certificate out of date
    /// is found at the next handshake.
    pub(crate) fn refused_by_a_list(&self, leaf: &CertificateDer<'_>) -> Option<Refusal> {
        let set = self.trust.set.load();
        match (**set).as_ref() {
            Some(set) => set.checks.lists(leaf).err(),
            None => Some(Refusal::Unreadable),
        }
    }

    fn admit_at_handshake(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<(), rustls::Error> {
        self.admit(leaf, intermediates, now)
            .map(drop)
            .map_err(|refusal| {
                debug!(
                    reason = refusal.code(),
                    "a peer was refused at the handshake"
                );
                refused(refusal)
            })
    }

    fn verify_signature(
        &self,
        tls13: bool,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        let algorithms = &self.trust.provider.signature_verification_algorithms;
        if tls13 {
            verify_tls13_signature(message, cert, dss, algorithms)
        } else {
            verify_tls12_signature(message, cert, dss, algorithms)
        }
    }

    fn schemes(&self) -> Vec<SignatureScheme> {
        self.trust
            .provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// `refusal` as the error a handshake ends with. One certificate error for
/// every reason: the peer learns that it was refused, not why.
pub(crate) fn refused(refusal: Refusal) -> rustls::Error {
    rustls::Error::InvalidCertificate(CertificateError::Other(OtherError(Arc::new(refusal))))
}

/// The reason this side refused its peer, when `error` is a handshake that
/// ended so. `None` for every other failure, the peer's refusal of this side
/// included: that arrives as an alert with no reason.
pub fn refusal_of(error: &io::Error) -> Option<Refusal> {
    let error = error.get_ref()?.downcast_ref::<rustls::Error>()?;
    match error {
        rustls::Error::InvalidCertificate(CertificateError::Other(OtherError(inner))) => {
            inner.downcast_ref::<Refusal>().copied()
        }
        _ => None,
    }
}

/// The verifier of a peer's certificate, for either side of a connection.
/// It asks for no host name: the peer is known by its URI name.
#[derive(Debug)]
pub(crate) struct Verifier(pub(crate) Arc<Rule>);

impl ServerCertVerifier for Verifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        self.0
            .admit_at_handshake(end_entity, intermediates, now)
            .map(|()| ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_signature(false, message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_signature(true, message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.schemes()
    }
}

impl ClientCertVerifier for Verifier {
    /// No hint: a client has one certificate, and the roots are no secret
    /// worth a larger handshake.
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        self.0
            .admit_at_handshake(end_entity, intermediates, now)
            .map(|()| ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_signature(false, message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.0.verify_signature(true, message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.schemes()
    }
}

/// This side's own certificate and key, of the set in use. None while the
/// files do not read, which ends the handshake.
#[derive(Debug)]
pub(crate) struct Identity(pub(crate) Arc<Inner>);

impl ResolvesClientCert for Identity {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        self.0.identity()
    }

    fn has_certs(&self) -> bool {
        true
    }
}

impl ResolvesServerCert for Identity {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.0.identity()
    }
}
