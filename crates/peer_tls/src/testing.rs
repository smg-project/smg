//! Test support, also for other crates under the `test-util` feature. The functions here panic: a
//! fixture that cannot be made is the test's failure.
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

const UNKNOWN_EXTENSION: &[u64] = &[1, 3, 6, 1, 4, 1, 55555, 7, 1];

pub const ROUTER: &str = "spiffe://example/router";
pub const GATEWAY: &str = "spiffe://example/gateway";
pub const ENGINE: &str = "spiffe://example/engine/org/model-a";
pub const H2: &[&[u8]] = &[b"h2"];

pub struct Authority {
    pub root_pem: String,
    intermediate_pem: String,
    issuer: Issuer<'static, KeyPair>,
    issued: AtomicU32,
}

#[derive(Clone)]
pub struct Issued {
    pub chain_pem: String,
    pub key_pem: String,
    pub serial: String,
}

impl Authority {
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

    /// The profile the rules are made for: no subject, one critical URI name, a serial of 16 bytes,
    /// and a non-critical extension that no reader knows.
    pub fn issue(&self, uri: &str) -> Issued {
        self.issue_with(|params| {
            params.subject_alt_names = vec![SanType::URI(uri.try_into().expect("an IA5 string"))];
        })
    }

    pub fn issue_for(&self, uri: &str, life: std::time::Duration) -> Issued {
        self.issue_with(|params| {
            params.subject_alt_names = vec![SanType::URI(uri.try_into().expect("an IA5 string"))];
            params.not_after = OffsetDateTime::now_utc() + life;
        })
    }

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

pub fn lines(serials: &[&str]) -> String {
    serials.iter().map(|serial| format!("{serial}\n")).collect()
}

pub struct PlainFiles {
    pub directory: TempDir,
}

impl PlainFiles {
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

    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    pub fn put(&self, name: &str, content: &str) {
        let staged = self.path(&format!(".{name}.new"));
        fs::write(&staged, content).expect("a write");
        fs::rename(staged, self.path(name)).expect("a rename");
    }

    pub fn files(&self) -> PeerTlsFiles {
        PeerTlsFiles {
            cert_chain: self.path("chain.pem"),
            private_key: self.path("key.pem"),
            roots: vec![self.path("roots.pem")],
            deny_list: Some(self.path("deny.txt")),
            allow_list: Some(self.path("allow.txt")),
        }
    }

    pub fn trust(&self) -> PeerTrust {
        PeerTrust::load(self.files()).expect("files that read")
    }
}

/// The form of a Kubernetes mounted volume: each set of files in a directory of its own, the link
/// `..data` naming the set in use, and each file a link into `..data`.
#[cfg(unix)]
pub struct MountedFiles {
    pub directory: TempDir,
    sets: AtomicU32,
}

#[cfg(unix)]
impl MountedFiles {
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

    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    pub fn stage(&self, set: &[(&str, &str)]) -> String {
        let name = format!("..{:08}", self.sets.fetch_add(1, Ordering::Relaxed) + 1);
        let directory = self.path(&name);
        fs::create_dir(&directory).expect("a directory");
        for (file, content) in set {
            fs::write(directory.join(file), content).expect("a write");
        }
        name
    }

    pub fn point_at(&self, name: &str) {
        let staged = self.path("..data_tmp");
        symlink(name, &staged).expect("a link");
        fs::rename(staged, self.path("..data")).expect("a rename");
    }

    pub fn put(&self, set: &[(&str, &str)]) {
        let name = self.stage(set);
        self.point_at(&name);
    }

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

pub struct Pair {
    pub authority: Authority,
    pub dialer: Issued,
    pub dialer_files: PlainFiles,
    pub dialer_trust: PeerTrust,
    pub listener: Issued,
    pub listener_files: PlainFiles,
    pub listener_trust: PeerTrust,
}

impl Pair {
    #[must_use]
    pub fn new() -> Self {
        let authority = Authority::new();
        let dialer = authority.issue(ROUTER);
        let listener = authority.issue(ENGINE);
        Self::of(authority, dialer, listener)
    }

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

    pub fn connector(&self, names: &[&str]) -> Connector {
        self.dialer_trust
            .connector(Names::one_of(names).expect("names"), H2)
            .expect("a connector")
    }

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

pub fn check_dates_ahead(trust: &PeerTrust, ahead: std::time::Duration) {
    let now = std::time::Duration::from_secs(UnixTime::now().as_secs()) + ahead;
    trust.recheck_at(UnixTime::since_unix_epoch(now));
}

pub type Dialed = io::Result<(client::TlsStream<DuplexStream>, Live)>;
pub type Accepted = io::Result<(server::TlsStream<DuplexStream>, Live)>;

pub async fn handshake(connector: &Connector, acceptor: &Acceptor) -> (Dialed, Accepted) {
    let (near, far) = duplex(64 * 1024);
    tokio::join!(connector.connect(near), acceptor.accept(far))
}

pub fn any_name() -> ServerName<'static> {
    ServerName::try_from("peer.test").expect("a name")
}

pub fn chain_of(issued: &Issued) -> Vec<CertificateDer<'static>> {
    CertificateDer::pem_slice_iter(issued.chain_pem.as_bytes())
        .collect::<Result<_, _>>()
        .expect("certificates in PEM")
}

pub fn key_of(issued: &Issued) -> PrivateKeyDer<'static> {
    PrivateKeyDer::from_pem_slice(issued.key_pem.as_bytes()).expect("a key in PEM")
}

/// Outside the rules: presents `own`, takes any server certificate, keeps every ticket.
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
