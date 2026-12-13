//! Test support, for this crate's tests and for the tests of a crate that
//! dials or accepts under the rules (the `test-util` feature): an authority
//! that issues certificates, a directory of rule files in either form, and a
//! handshake over an in-memory pipe. A fixture that cannot be made is the
//! test's failure, so the functions here panic.
#![expect(
    clippy::expect_used,
    reason = "test support: a fixture that cannot be made is a test failure"
)]

#[cfg(unix)]
use std::os::unix::fs::symlink;
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use rcgen::{
    BasicConstraints, CertificateParams, CustomExtension, DistinguishedName, DnType, IsCa, Issuer,
    KeyPair, SanType, SerialNumber,
};
use rustls::{
    client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    crypto::CryptoProvider,
    pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, ServerName, UnixTime},
    version::TLS13,
    ClientConfig, DigitallySignedStruct, SignatureScheme,
};
use tempfile::TempDir;
use time::{Duration, OffsetDateTime};
use tokio::io::{duplex, DuplexStream};
use tokio_rustls::{client, server};

use crate::{Acceptor, Connector, Live, Names, PeerTlsFiles, PeerTrust};

/// An OID under a private arc that no reader knows.
const UNKNOWN_EXTENSION: &[u64] = &[1, 3, 6, 1, 4, 1, 55555, 7, 1];

/// The name of a router.
pub const ROUTER: &str = "spiffe://example/router";
/// The name of a gateway.
pub const GATEWAY: &str = "spiffe://example/gateway";
/// The name of an engine of the model `org/model-a`.
pub const ENGINE: &str = "spiffe://example/engine/org/model-a";
/// The ALPN list of an HTTP/2 end.
pub const H2: &[&[u8]] = &[b"h2"];

/// A root, an intermediate under it, and the certificates the intermediate
/// issues.
pub struct Authority {
    /// The root, as a roots file holds it.
    pub root_pem: String,
    intermediate_pem: String,
    issuer: Issuer<'static, KeyPair>,
    issued: AtomicU32,
}

/// A certificate with its key, as the files hold them.
#[derive(Clone)]
pub struct Issued {
    /// The certificate, then the intermediate.
    pub chain_pem: String,
    /// The key of the certificate.
    pub key_pem: String,
    /// The serial of the certificate, as a line of a list holds it and as
    /// [`Peer::serial`](crate::Peer::serial) shows it.
    pub serial: String,
}

impl Authority {
    /// A new root and intermediate.
    #[must_use]
    pub fn new() -> Self {
        let root_key = KeyPair::generate().expect("a key");
        let mut root = CertificateParams::default();
        root.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        root.distinguished_name
            .push(DnType::CommonName, "test root");
        let root_pem = root.self_signed(&root_key).expect("a root").pem();
        let root_issuer = Issuer::new(root, root_key);

        let key = KeyPair::generate().expect("a key");
        let mut intermediate = CertificateParams::default();
        intermediate.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        intermediate
            .distinguished_name
            .push(DnType::CommonName, "test intermediate");
        let intermediate_pem = intermediate
            .signed_by(&key, &root_issuer)
            .expect("an intermediate")
            .pem();
        Self {
            root_pem,
            intermediate_pem,
            issuer: Issuer::new(intermediate, key),
            issued: AtomicU32::new(0),
        }
    }

    /// A certificate of the profile the rules are made for: no subject, one
    /// critical URI name, a serial of 16 bytes, and a non-critical extension
    /// that no reader knows.
    pub fn issue(&self, uri: &str) -> Issued {
        self.issue_with(|params| {
            params.subject_alt_names = vec![SanType::URI(uri.try_into().expect("an IA5 string"))];
        })
    }

    /// [`Self::issue`] for a certificate that runs out of date `life` from
    /// now, to the second: a test of another crate waits for its end.
    pub fn issue_for(&self, uri: &str, life: std::time::Duration) -> Issued {
        self.issue_with(|params| {
            params.subject_alt_names = vec![SanType::URI(uri.try_into().expect("an IA5 string"))];
            params.not_after = OffsetDateTime::now_utc() + life;
        })
    }

    /// A certificate of the profile, after `change` had its way with it.
    pub fn issue_with(&self, change: impl FnOnce(&mut CertificateParams)) -> Issued {
        let number = self.issued.fetch_add(1, Ordering::Relaxed) + 1;
        let mut serial = [0x4e_u8; 16];
        serial[12..].copy_from_slice(&number.to_be_bytes());
        let mut params = CertificateParams::default();
        params.distinguished_name = DistinguishedName::new();
        params.serial_number = Some(SerialNumber::from_slice(&serial));
        params.not_before = OffsetDateTime::now_utc() - Duration::minutes(5);
        params.not_after = OffsetDateTime::now_utc() + Duration::hours(1);
        params.custom_extensions = vec![CustomExtension::from_oid_content(
            UNKNOWN_EXTENSION,
            vec![0x05, 0x00],
        )];
        change(&mut params);
        // The serial the certificate is signed with: `change` may have
        // given it another.
        let serial = params
            .serial_number
            .as_ref()
            .map(|serial| crate::rule::shown_serial(serial.as_ref()))
            .expect("a serial");
        let key = KeyPair::generate().expect("a key");
        let certificate = params.signed_by(&key, &self.issuer).expect("a certificate");
        Issued {
            chain_pem: format!("{}{}", certificate.pem(), self.intermediate_pem),
            key_pem: key.serialize_pem(),
            serial,
        }
    }
}

impl Default for Authority {
    fn default() -> Self {
        Self::new()
    }
}

/// The lines of a list file.
pub fn lines(serials: &[&str]) -> String {
    serials.iter().map(|serial| format!("{serial}\n")).collect()
}

/// A directory of rule files, each a plain file that changes by a rename.
pub struct PlainFiles {
    /// The directory, removed with the value.
    pub directory: TempDir,
}

impl PlainFiles {
    /// The files of `own` under `authority`, with an empty deny list and
    /// `allow` as the allow list.
    pub fn new(authority: &Authority, own: &Issued, allow: &[&str]) -> Self {
        let files = Self {
            directory: TempDir::new().expect("a directory"),
        };
        files.put("chain.pem", &own.chain_pem);
        files.put("key.pem", &own.key_pem);
        files.put("roots.pem", &authority.root_pem);
        files.put("deny.txt", "");
        files.put("allow.txt", &lines(allow));
        files
    }

    /// The path of the file `name`.
    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    /// Replaces one file by a rename, as a careful writer does.
    pub fn put(&self, name: &str, content: &str) {
        let staged = self.path(&format!(".{name}.new"));
        fs::write(&staged, content).expect("a write");
        fs::rename(staged, self.path(name)).expect("a rename");
    }

    /// The five files, as a configuration names them.
    pub fn files(&self) -> PeerTlsFiles {
        PeerTlsFiles {
            cert_chain: self.path("chain.pem"),
            private_key: self.path("key.pem"),
            roots: vec![self.path("roots.pem")],
            deny_list: Some(self.path("deny.txt")),
            allow_list: Some(self.path("allow.txt")),
        }
    }

    /// The files, loaded.
    pub fn trust(&self) -> PeerTrust {
        PeerTrust::load(self.files()).expect("files that read")
    }
}

/// A directory in the form of a Kubernetes mounted volume: each set of
/// files in a directory of its own, the link `..data` naming the set in
/// use, and each file a link into `..data`.
#[cfg(unix)]
pub struct MountedFiles {
    /// The directory, removed with the value.
    pub directory: TempDir,
    sets: AtomicU32,
}

#[cfg(unix)]
impl MountedFiles {
    /// A volume whose first set is `set`: each file by its name and content.
    pub fn new(set: &[(&str, &str)]) -> Self {
        let files = Self {
            directory: TempDir::new().expect("a directory"),
            sets: AtomicU32::new(0),
        };
        files.put(set);
        for (name, _) in set {
            symlink(Path::new("..data").join(name), files.path(name)).expect("a link");
        }
        files
    }

    /// The path of the file `name`, a link into the set in use.
    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    /// Writes a new set beside the one in use and returns its directory's
    /// name. [`MountedFiles::point_at`] puts it in use.
    pub fn stage(&self, set: &[(&str, &str)]) -> String {
        let name = format!("..{:08}", self.sets.fetch_add(1, Ordering::Relaxed) + 1);
        let directory = self.path(&name);
        fs::create_dir(&directory).expect("a directory");
        for (file, content) in set {
            fs::write(directory.join(file), content).expect("a write");
        }
        name
    }

    /// Moves `..data` to the set `name` by one rename.
    pub fn point_at(&self, name: &str) {
        let staged = self.path("..data_tmp");
        symlink(name, &staged).expect("a link");
        fs::rename(staged, self.path("..data")).expect("a rename");
    }

    /// A new set, in use.
    pub fn put(&self, set: &[(&str, &str)]) {
        let name = self.stage(set);
        self.point_at(&name);
    }

    /// The five files, as a configuration names them.
    pub fn files(&self) -> PeerTlsFiles {
        PeerTlsFiles {
            cert_chain: self.path("chain.pem"),
            private_key: self.path("key.pem"),
            roots: vec![self.path("roots.pem")],
            deny_list: Some(self.path("deny.txt")),
            allow_list: Some(self.path("allow.txt")),
        }
    }
}

/// A dialing side and an accepting side under one authority, each with its
/// own files, each on the other's allow list.
pub struct Pair {
    /// The authority of both sides.
    pub authority: Authority,
    /// The certificate of the side that dials.
    pub dialer: Issued,
    /// The files of the side that dials.
    pub dialer_files: PlainFiles,
    /// The files of the side that dials, loaded.
    pub dialer_trust: PeerTrust,
    /// The certificate of the side that accepts.
    pub listener: Issued,
    /// The files of the side that accepts.
    pub listener_files: PlainFiles,
    /// The files of the side that accepts, loaded.
    pub listener_trust: PeerTrust,
}

impl Pair {
    /// A router that dials an engine.
    #[must_use]
    pub fn new() -> Self {
        let authority = Authority::new();
        let dialer = authority.issue(ROUTER);
        let listener = authority.issue(ENGINE);
        Self::of(authority, dialer, listener)
    }

    /// The two sides of `dialer` and `listener`, both issued by `authority`.
    pub fn of(authority: Authority, dialer: Issued, listener: Issued) -> Self {
        let allow = [dialer.serial.as_str(), listener.serial.as_str()];
        let dialer_files = PlainFiles::new(&authority, &dialer, &allow);
        let listener_files = PlainFiles::new(&authority, &listener, &allow);
        Self {
            dialer_trust: dialer_files.trust(),
            listener_trust: listener_files.trust(),
            authority,
            dialer,
            dialer_files,
            listener,
            listener_files,
        }
    }

    /// The dialer for peers named `names`.
    pub fn connector(&self, names: &[&str]) -> Connector {
        self.dialer_trust
            .connector(Names::one_of(names).expect("names"), H2)
            .expect("a connector")
    }

    /// The acceptor for peers named `names`.
    pub fn acceptor(&self, names: &[&str]) -> Acceptor {
        self.listener_trust
            .acceptor(Names::one_of(names).expect("names"), H2)
            .expect("an acceptor")
    }
}

impl Default for Pair {
    fn default() -> Self {
        Self::new()
    }
}

/// The check of the dates the watch of `trust` runs once a minute, as if
/// the time were `ahead` of now: the way a test of another crate sees a
/// certificate run out of date without waiting for it.
pub fn check_dates_ahead(trust: &PeerTrust, ahead: std::time::Duration) {
    let now = std::time::Duration::from_secs(UnixTime::now().as_secs()) + ahead;
    trust.recheck_at(UnixTime::since_unix_epoch(now));
}

/// What a handshake gave the side that dialed.
pub type Dialed = io::Result<(client::TlsStream<DuplexStream>, Live)>;
/// What a handshake gave the side that accepted.
pub type Accepted = io::Result<(server::TlsStream<DuplexStream>, Live)>;

/// One handshake between the two, over a pipe in memory.
pub async fn handshake(connector: &Connector, acceptor: &Acceptor) -> (Dialed, Accepted) {
    let (near, far) = duplex(64 * 1024);
    tokio::join!(connector.connect(near), acceptor.accept(far))
}

/// A name for a dial that stands outside the rules. Nobody checks it.
pub fn any_name() -> ServerName<'static> {
    ServerName::try_from("peer.test").expect("a name")
}

/// The chain of `issued`, as rustls takes it.
pub fn chain_of(issued: &Issued) -> Vec<CertificateDer<'static>> {
    CertificateDer::pem_slice_iter(issued.chain_pem.as_bytes())
        .collect::<Result<_, _>>()
        .expect("certificates in PEM")
}

/// The key of `issued`, as rustls takes it.
pub fn key_of(issued: &Issued) -> PrivateKeyDer<'static> {
    PrivateKeyDer::from_pem_slice(issued.key_pem.as_bytes()).expect("a key in PEM")
}

/// A TLS 1.3 client outside the rules: it presents `own`, takes any server
/// certificate, and keeps every ticket it is sent.
pub fn stock_client(own: &Issued) -> Arc<ClientConfig> {
    let provider = Arc::new(crate::provider());
    Arc::new(
        ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&TLS13])
            .expect("a configuration")
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AnyServer(provider)))
            .with_client_auth_cert(chain_of(own), key_of(own))
            .expect("a certificate"),
    )
}

/// A TLS 1.3 client outside the rules that presents no certificate, and
/// takes any server certificate.
pub fn bare_client() -> Arc<ClientConfig> {
    let provider = Arc::new(crate::provider());
    Arc::new(
        ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&TLS13])
            .expect("a configuration")
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AnyServer(provider)))
            .with_no_client_auth(),
    )
}

/// A verifier that takes any server certificate, for a client that stands
/// outside the rules.
#[derive(Debug)]
pub struct AnyServer(pub Arc<CryptoProvider>);

impl ServerCertVerifier for AnyServer {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}
