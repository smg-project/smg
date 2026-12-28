use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{ConnectInfo, Extension},
    routing::get,
    Json, Router,
};
use bytes::Bytes;
use openssl::{
    asn1::Asn1Time,
    bn::{BigNum, MsbOption},
    hash::MessageDigest,
    pkey::{PKey, Private},
    rsa::Rsa,
    ssl::{SslConnector, SslMethod, SslVerifyMode},
    x509::{
        extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
        X509Builder, X509NameBuilder, X509,
    },
};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::*;

#[cfg(unix)]
mod unix_key_permissions {
    use std::{
        io::Write,
        os::unix::fs::PermissionsExt,
        path::Path,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    use tracing_subscriber::Layer;

    use super::{shared_mode, shared_private_key_mode, warn_if_private_key_is_shared};
    use crate::observability::logging::test_support::test_subscriber;

    fn key_file(mode: u32) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        // The content is not shaped like a key, for the pre-commit hook that looks for one.
        file.write_all(b"not a key\n").expect("write");
        std::fs::set_permissions(file.path(), std::fs::Permissions::from_mode(mode))
            .expect("set the mode");
        file
    }

    struct Warnings(Arc<AtomicUsize>);

    impl<S: tracing::Subscriber> Layer<S> for Warnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() == tracing::Level::WARN {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn a_key_file_open_to_more_than_its_owner_is_shared() {
        assert_eq!(shared_mode(0o644, true), Some(0o644));
        assert_eq!(shared_mode(0o640, true), Some(0o640));
        assert_eq!(shared_mode(0o600, true), None);
        assert_eq!(shared_mode(0o400, true), None);
        assert_eq!(
            shared_mode(0o640, false),
            None,
            "group read of another user's key"
        );
        assert_eq!(shared_mode(0o440, false), None);
        assert_eq!(shared_mode(0o660, false), Some(0o660), "group write");
        assert_eq!(shared_mode(0o644, false), Some(0o644), "others read");
        assert_eq!(shared_mode(0o602, false), Some(0o602), "others write");
    }

    #[test]
    fn a_key_file_readable_by_its_group_or_by_others_is_shared() {
        assert_eq!(shared_private_key_mode(key_file(0o644).path()), Some(0o644));
        assert_eq!(shared_private_key_mode(key_file(0o640).path()), Some(0o640));
        assert_eq!(shared_private_key_mode(key_file(0o600).path()), None);
        assert_eq!(shared_private_key_mode(key_file(0o400).path()), None);
        assert_eq!(
            shared_private_key_mode(Path::new("/nonexistent/private-key.pem")),
            None,
            "a file that cannot be read is the loader's error, not a mode finding"
        );
    }

    #[test]
    fn a_shared_key_file_warns_once_and_a_private_one_not_at_all() {
        let warnings = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(Warnings(warnings.clone()));
        warn_if_private_key_is_shared(key_file(0o600).path(), "--tls-key-path");
        assert_eq!(warnings.load(Ordering::Relaxed), 0, "a 0600 key file");
        warn_if_private_key_is_shared(key_file(0o644).path(), "--tls-key-path");
        assert_eq!(warnings.load(Ordering::Relaxed), 1, "a 0644 key file");
    }
}

struct TestPki {
    ca_cert: X509,
    ca_key: PKey<Private>,
    ca_pem: Vec<u8>,
}

struct IssuedCert {
    cert: X509,
    cert_pem: Vec<u8>,
    key_pem: Vec<u8>,
}

impl TestPki {
    fn new(ca_cn: &str) -> Self {
        let ca_key = generate_rsa_key();
        let mut name = X509NameBuilder::new().expect("name builder");
        name.append_entry_by_text("CN", ca_cn).expect("CN");
        let name = name.build();

        let mut builder = X509Builder::new().expect("x509 builder");
        builder.set_version(2).expect("v3");
        builder.set_serial_number(&random_serial()).expect("serial");
        builder.set_subject_name(&name).expect("subject");
        builder.set_issuer_name(&name).expect("issuer");
        builder.set_pubkey(&ca_key).expect("pubkey");
        builder
            .set_not_before(&Asn1Time::days_from_now(0).expect("not before"))
            .expect("set not before");
        builder
            .set_not_after(&Asn1Time::days_from_now(365).expect("not after"))
            .expect("set not after");
        builder
            .append_extension(
                BasicConstraints::new()
                    .critical()
                    .ca()
                    .build()
                    .expect("basic constraints"),
            )
            .expect("append basic constraints");
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .key_cert_sign()
                    .crl_sign()
                    .build()
                    .expect("key usage"),
            )
            .expect("append key usage");
        builder
            .sign(&ca_key, MessageDigest::sha256())
            .expect("sign CA");
        let ca_cert = builder.build();
        let ca_pem = ca_cert.to_pem().expect("CA pem");
        Self {
            ca_cert,
            ca_key,
            ca_pem,
        }
    }

    fn issue_server(&self, cn: &str) -> IssuedCert {
        let key = generate_rsa_key();
        let mut name = X509NameBuilder::new().expect("name builder");
        name.append_entry_by_text("CN", cn).expect("CN");
        let name = name.build();

        let mut builder = X509Builder::new().expect("x509 builder");
        builder.set_version(2).expect("v3");
        builder.set_serial_number(&random_serial()).expect("serial");
        builder.set_subject_name(&name).expect("subject");
        builder
            .set_issuer_name(self.ca_cert.subject_name())
            .expect("issuer");
        builder.set_pubkey(&key).expect("pubkey");
        builder
            .set_not_before(&Asn1Time::days_from_now(0).expect("not before"))
            .expect("set not before");
        builder
            .set_not_after(&Asn1Time::days_from_now(365).expect("not after"))
            .expect("set not after");
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .digital_signature()
                    .key_encipherment()
                    .build()
                    .expect("key usage"),
            )
            .expect("append key usage");
        builder
            .append_extension(ExtendedKeyUsage::new().server_auth().build().expect("eku"))
            .expect("append eku");
        let san = SubjectAlternativeName::new()
            .dns("localhost")
            .ip("127.0.0.1")
            .build(&builder.x509v3_context(Some(&self.ca_cert), None))
            .expect("san");
        builder.append_extension(san).expect("append san");
        builder
            .sign(&self.ca_key, MessageDigest::sha256())
            .expect("sign server");
        let cert = builder.build();
        IssuedCert {
            cert_pem: cert.to_pem().expect("server pem"),
            key_pem: key.private_key_to_pem_pkcs8().expect("server key pem"),
            cert,
        }
    }

    fn issue_client(
        &self,
        cn: &str,
        spiffe_uri: Option<&str>,
        dns_san: Option<&str>,
    ) -> IssuedCert {
        let key = generate_rsa_key();
        let mut name = X509NameBuilder::new().expect("name builder");
        name.append_entry_by_text("O", "TestOrg").expect("O");
        name.append_entry_by_text("CN", cn).expect("CN");
        let name = name.build();

        let mut builder = X509Builder::new().expect("x509 builder");
        builder.set_version(2).expect("v3");
        builder.set_serial_number(&random_serial()).expect("serial");
        builder.set_subject_name(&name).expect("subject");
        builder
            .set_issuer_name(self.ca_cert.subject_name())
            .expect("issuer");
        builder.set_pubkey(&key).expect("pubkey");
        builder
            .set_not_before(&Asn1Time::days_from_now(0).expect("not before"))
            .expect("set not before");
        builder
            .set_not_after(&Asn1Time::days_from_now(365).expect("not after"))
            .expect("set not after");
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .digital_signature()
                    .build()
                    .expect("key usage"),
            )
            .expect("append key usage");
        builder
            .append_extension(ExtendedKeyUsage::new().client_auth().build().expect("eku"))
            .expect("append eku");
        if spiffe_uri.is_some() || dns_san.is_some() {
            let mut san_builder = SubjectAlternativeName::new();
            if let Some(uri) = spiffe_uri {
                san_builder.uri(uri);
            }
            if let Some(dns) = dns_san {
                san_builder.dns(dns);
            }
            let san = san_builder
                .build(&builder.x509v3_context(Some(&self.ca_cert), None))
                .expect("san");
            builder.append_extension(san).expect("append san");
        }
        builder
            .sign(&self.ca_key, MessageDigest::sha256())
            .expect("sign client");
        let cert = builder.build();
        IssuedCert {
            cert_pem: cert.to_pem().expect("client pem"),
            key_pem: key.private_key_to_pem_pkcs8().expect("client key pem"),
            cert,
        }
    }
}

fn generate_rsa_key() -> PKey<Private> {
    let rsa = Rsa::generate(2048).expect("rsa key");
    PKey::from_rsa(rsa).expect("pkey")
}

fn random_serial() -> openssl::asn1::Asn1Integer {
    let mut bn = BigNum::new().expect("bn");
    bn.rand(128, MsbOption::MAYBE_ZERO, false).expect("rand");
    bn.to_asn1_integer().expect("asn1 int")
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut acc, b| {
            use std::fmt::Write as _;
            let _ = write!(acc, "{b:02x}");
            acc
        })
}

fn spawn_mtls_test_server_with_stream(
    rustls_config: RustlsConfig,
    validation: ActiveValidation,
    client_auth: Option<TlsClientAuthMode>,
) -> (SocketAddr, HttpsListenerHandle, watch::Sender<bool>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let handle = HttpsListenerHandle::new();
    let (stop_stream_tx, stop_stream_rx) = watch::channel(false);
    let app = Router::new()
        .route(
            "/whoami",
            get(
                |ConnectInfo(peer): ConnectInfo<SocketAddr>,
                 identity: Option<Extension<ClientCertIdentity>>| async move {
                    match identity {
                        Some(Extension(id)) => Json(json!({
                            "authenticated": true,
                            "peer": peer.to_string(),
                            "subject": id.subject,
                            "spiffe_uri": id.spiffe_uri(),
                            "uri_sans": id.uri_sans,
                            "dns_sans": id.dns_sans,
                            "sha256": hex_encode(&id.sha256),
                        })),
                        None => Json(json!({
                            "authenticated": false,
                            "peer": peer.to_string(),
                        })),
                    }
                },
            ),
        )
        .route("/empty", get(|| async { StatusCode::NO_CONTENT }))
        .route(
            "/stream",
            get({
                let stop_stream_rx = stop_stream_rx.clone();
                move || {
                    let stop_stream_rx = stop_stream_rx.clone();
                    async move {
                        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
                        #[expect(
                            clippy::disallowed_methods,
                            reason = "test stream producer exits once gate flips or receiver drops"
                        )]
                        tokio::spawn(async move {
                            let mut seq = 0u64;
                            while !*stop_stream_rx.borrow() {
                                if tx
                                    .send(Ok(Bytes::from(format!("chunk-{seq}\n"))))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                                seq += 1;
                                time::sleep(Duration::from_millis(2)).await;
                            }
                        });
                        Body::from_stream(ReceiverStream::new(rx))
                    }
                }
            }),
        );

    let server = prepare_https_listener(HttpsListenerParams {
        tcp_listener: listener,
        local_addr: addr,
        router: app,
        tls_state: ListenerTlsState {
            rustls_config,
            active_validation: validation,
            client_auth,
        },
        timeouts: ConnectionTimeouts::disabled(),
        http2_connection_window_bytes: None,
        listener: BoundedListener::Data,
        max_connections: 0,
        handle: handle.clone(),
    })
    .expect("prepare_https_listener");

    #[expect(
        clippy::disallowed_methods,
        reason = "short-lived loopback server for unit test"
    )]
    tokio::spawn(async move {
        let _ = server.await;
    });
    (addr, handle, stop_stream_tx)
}

fn spawn_mtls_test_server(
    rustls_config: RustlsConfig,
    validation: ActiveValidation,
    client_auth: Option<TlsClientAuthMode>,
) -> (SocketAddr, HttpsListenerHandle) {
    let (addr, handle, _stop_tx) =
        spawn_mtls_test_server_with_stream(rustls_config, validation, client_auth);
    (addr, handle)
}

async fn https_whoami(
    addr: SocketAddr,
    server_ca: &X509,
    client: Option<&IssuedCert>,
) -> Result<(u16, Value), String> {
    let server_ca = server_ca.clone();
    let client_pair = client.map(|c| (c.cert.clone(), c.key_pem.clone()));
    task::spawn_blocking(move || {
        let mut connector = SslConnector::builder(SslMethod::tls()).map_err(|e| e.to_string())?;
        connector.set_verify(SslVerifyMode::PEER);
        connector
            .cert_store_mut()
            .add_cert(server_ca)
            .map_err(|e| e.to_string())?;
        if let Some((cert, key_pem)) = client_pair {
            let pkey = PKey::private_key_from_pem(&key_pem).map_err(|e| e.to_string())?;
            connector
                .set_certificate(&cert)
                .map_err(|e| e.to_string())?;
            connector
                .set_private_key(&pkey)
                .map_err(|e| e.to_string())?;
            connector.check_private_key().map_err(|e| e.to_string())?;
        }
        let connector = connector.build();
        let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
            .map_err(|e| format!("tcp connect: {e}"))?;
        tcp.set_read_timeout(Some(Duration::from_secs(3)))
            .map_err(|e| e.to_string())?;
        tcp.set_write_timeout(Some(Duration::from_secs(3)))
            .map_err(|e| e.to_string())?;
        let mut stream = connector
            .connect("localhost", tcp)
            .map_err(|e| format!("tls handshake: {e}"))?;
        stream
            .write_all(b"GET /whoami HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .map_err(|e| format!("write: {e}"))?;
        stream.flush().map_err(|e| format!("flush: {e}"))?;
        let mut buf = Vec::new();
        stream
            .read_to_end(&mut buf)
            .map_err(|e| format!("read: {e}"))?;
        if buf.is_empty() {
            return Err("empty response (peer closed connection after handshake)".to_string());
        }
        parse_http_json_response(&buf)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn read_http1_response<R: BufRead>(reader: &mut R) -> Result<(u16, String, Vec<u8>), String> {
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read status line: {e}"))?;
    if n == 0 {
        return Err("empty response (EOF before status line)".to_string());
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("missing status code in {status_line:?}"))?;

    let mut headers = String::new();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut connection_close = false;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header line: {e}"))?;
        if read == 0 {
            return Err("EOF before end of HTTP headers".to_string());
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if let Some(val) = lower.strip_prefix("content-length:") {
            content_length = Some(
                val.trim()
                    .parse()
                    .map_err(|e| format!("invalid content-length {val:?}: {e}"))?,
            );
        } else if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        } else if lower.starts_with("connection:") && lower.contains("close") {
            connection_close = true;
        }
        headers.push_str(&lower);
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            let hex = size_line.split(';').next().unwrap_or("").trim();
            let size = usize::from_str_radix(hex, 16)
                .map_err(|e| format!("invalid chunk size {size_line:?}: {e}"))?;
            if size == 0 {
                loop {
                    let mut trailer = String::new();
                    let read = reader
                        .read_line(&mut trailer)
                        .map_err(|e| format!("read chunk trailer: {e}"))?;
                    if read == 0 || trailer == "\r\n" || trailer == "\n" {
                        break;
                    }
                }
                break;
            }
            let start = body.len();
            body.resize(start + size, 0);
            reader
                .read_exact(&mut body[start..])
                .map_err(|e| format!("read chunk data: {e}"))?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| format!("read chunk CRLF: {e}"))?;
        }
    } else if let Some(len) = content_length {
        body.resize(len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body ({len} bytes): {e}"))?;
    } else if connection_close {
        reader
            .read_to_end(&mut body)
            .map_err(|e| format!("read body to EOF: {e}"))?;
    }

    Ok((status, headers, body))
}

fn parse_http_json_response(raw: &[u8]) -> Result<(u16, Value), String> {
    let mut reader = BufReader::new(raw);
    let (status, _headers, body) = read_http1_response(&mut reader)?;
    let json: Value = serde_json::from_slice(&body).map_err(|e| {
        format!(
            "invalid JSON body {:?}: {e}",
            String::from_utf8_lossy(&body)
        )
    })?;
    Ok((status, json))
}

fn rotate_file(path: &Path, bytes: &[u8]) {
    let staged = path.with_extension("staged");
    std::fs::write(&staged, bytes).expect("write staged");
    std::fs::rename(&staged, path).expect("rename staged");
}

#[test]
fn client_cert_identity_extracts_subject_sans_and_sha256() {
    let pki = TestPki::new("unit-ca");
    let client = pki.issue_client(
        "alice",
        Some("spiffe://cluster.local/ns/prod/sa/alice"),
        Some("Alice.Internal"),
    );
    let der = client.cert.to_der().expect("der");
    let expected_sha256: [u8; 32] = Sha256::digest(&der).into();

    let id = ClientCertIdentity::from_der(&der).expect("parsed identity");
    assert!(id.subject.contains("CN=alice"), "subject: {}", id.subject);
    assert!(id.subject.contains("O=TestOrg"), "subject: {}", id.subject);
    assert_eq!(
        id.spiffe_uri(),
        Some("spiffe://cluster.local/ns/prod/sa/alice")
    );
    assert_eq!(
        id.uri_sans,
        vec!["spiffe://cluster.local/ns/prod/sa/alice".to_string()]
    );
    assert_eq!(id.dns_sans, vec!["alice.internal".to_string()]);
    assert_eq!(id.sha256, expected_sha256);

    assert!(
        ClientCertIdentity::from_der(b"not valid DER").is_none(),
        "malformed DER must return None"
    );
}

#[test]
fn build_server_config_validates_inputs() {
    let pki_a = TestPki::new("ca-a");
    let pki_b = TestPki::new("ca-b");
    let server_a = pki_a.issue_server("localhost");
    let server_b = pki_b.issue_server("localhost");

    assert!(build_server_config(b"", &server_a.key_pem, &[], None).is_err());
    assert!(build_server_config(&server_a.cert_pem, b"not a key", &[], None).is_err());
    let mut two_keys = server_a.key_pem.clone();
    two_keys.extend_from_slice(&server_b.key_pem);
    let two_key_err = build_server_config(&server_a.cert_pem, &two_keys, &[], None)
        .err()
        .expect("two private keys in one PEM file must be rejected");
    assert!(
        two_key_err.contains("2 private keys"),
        "unexpected error: {two_key_err}"
    );
    assert!(build_server_config(&server_a.cert_pem, &server_b.key_pem, &[], None).is_err());
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[b"".to_vec()],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[b"-----BEGIN CERTIFICATE-----\nnotbase64\n-----END CERTIFICATE-----\n".to_vec()],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());

    let tls_only =
        build_server_config(&server_a.cert_pem, &server_a.key_pem, &[], None).expect("tls-only");
    assert!(
        tls_only.config.send_tls13_tickets > 0,
        "TLS-only listener must retain default TLS 1.3 session ticket resumption"
    );
    let mtls_default = build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        std::slice::from_ref(&pki_a.ca_pem),
        None,
    )
    .expect("mTLS default");
    assert_eq!(
        mtls_default.config.send_tls13_tickets, 0,
        "mTLS listener must disable TLS 1.3 session tickets"
    );
    let mtls_optional = build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[pki_a.ca_pem.clone(), pki_b.ca_pem],
        Some(TlsClientAuthMode::Optional),
    )
    .expect("mTLS optional");
    assert_eq!(
        mtls_optional.config.send_tls13_tickets, 0,
        "optional mTLS listener must disable TLS 1.3 session tickets"
    );
}

#[test]
fn tls_files_names_count_and_directory_grouping() {
    let plain = TlsFiles {
        cert: PathBuf::from("/etc/tls/server.crt"),
        key: PathBuf::from("/etc/tls/server.key"),
        client_cas: vec![],
    };
    assert_eq!(plain.count(), 2);
    assert_eq!(plain.names(), vec!["tls-cert-path", "tls-key-path"]);
    assert_eq!(plain.by_directory().len(), 1);

    let mtls = TlsFiles {
        cert: PathBuf::from("/etc/tls/server.crt"),
        key: PathBuf::from("/etc/tls/server.key"),
        client_cas: vec![
            PathBuf::from("/etc/cas/ca1.pem"),
            PathBuf::from("/etc/cas/ca2.pem"),
            PathBuf::from("/etc/cas/ca1.pem"),
        ],
    };
    assert_eq!(mtls.count(), 5);
    assert_eq!(
        mtls.names(),
        vec!["tls-cert-path", "tls-key-path", "tls-client-ca-paths"]
    );
    let dirs = mtls.by_directory();
    assert_eq!(dirs.len(), 2);
    assert_eq!(dirs[Path::new("/etc/cas")].len(), 2);
}

#[tokio::test]
async fn mtls_required_rejects_missing_cert_and_wrong_ca_and_attaches_identity() {
    let ca_trusted = TestPki::new("trusted-ca");
    let ca_untrusted = TestPki::new("untrusted-ca");
    let server = ca_trusted.issue_server("localhost");
    let valid_client = ca_trusted.issue_client(
        "workload-a",
        Some("spiffe://cluster.local/ns/ml/sa/client-a"),
        Some("client-a.local"),
    );
    let wrong_ca_client = ca_untrusted.issue_client("rogue", None, None);

    let BuiltServerConfig {
        config: cfg,
        verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        std::slice::from_ref(&ca_trusted.ca_pem),
        Some(TlsClientAuthMode::Required),
    )
    .expect("build mTLS required config");
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca_trusted.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let (addr, handle) = spawn_mtls_test_server(
        RustlsConfig::from_config(cfg),
        validation,
        Some(TlsClientAuthMode::Required),
    );

    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, None).await.is_err(),
        "missing client cert must be rejected under required mode"
    );

    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, Some(&wrong_ca_client))
            .await
            .is_err(),
        "client cert signed by untrusted CA must be rejected"
    );

    let (status, body) = https_whoami(addr, &ca_trusted.ca_cert, Some(&valid_client))
        .await
        .expect("valid mTLS request succeeds");
    assert_eq!(status, 200);
    assert_eq!(body["authenticated"], json!(true));
    assert!(
        body["subject"]
            .as_str()
            .is_some_and(|s| s.contains("CN=workload-a")),
        "unexpected subject: {body}"
    );
    assert_eq!(
        body["spiffe_uri"],
        json!("spiffe://cluster.local/ns/ml/sa/client-a")
    );
    assert_eq!(body["dns_sans"], json!(["client-a.local"]));
    let expected_sha = hex_encode(&Sha256::digest(valid_client.cert.to_der().expect("der")));
    assert_eq!(body["sha256"], json!(expected_sha));

    let ca_clone = ca_trusted.ca_cert.clone();
    let cert_clone = valid_client.cert.clone();
    let key_clone = valid_client.key_pem.clone();
    let bodies: Vec<Value> = task::spawn_blocking(move || {
        let mut connector = SslConnector::builder(SslMethod::tls()).expect("connector");
        connector.set_verify(SslVerifyMode::PEER);
        connector
            .cert_store_mut()
            .add_cert(ca_clone)
            .expect("add ca");
        connector.set_certificate(&cert_clone).expect("client cert");
        let pkey = PKey::private_key_from_pem(&key_clone).expect("pkey");
        connector.set_private_key(&pkey).expect("client key");
        let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).expect("tcp");
        tcp.set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        let stream = connector.build().connect("localhost", tcp).expect("tls");
        let mut reader = BufReader::new(stream);
        let mut results = Vec::new();
        for conn_header in ["keep-alive", "close"] {
            let req = format!(
                "GET /whoami HTTP/1.1\r\nHost: localhost\r\nConnection: {conn_header}\r\n\r\n"
            );
            reader.get_mut().write_all(req.as_bytes()).expect("write");
            reader.get_mut().flush().expect("flush");
            let (code, _headers, body) = read_http1_response(&mut reader).expect("read response");
            assert_eq!(code, 200);
            let val: Value = serde_json::from_slice(&body).expect("parse json body");
            results.push(val);
        }
        results
    })
    .await
    .expect("keep-alive task");
    assert_eq!(bodies[0], bodies[1]);
    assert_eq!(bodies[0]["sha256"], json!(expected_sha));

    handle.shutdown();
}

#[tokio::test]
async fn mtls_optional_allows_unauthenticated_and_rejects_wrong_ca_and_attaches_valid_identity() {
    let ca_trusted = TestPki::new("trusted-opt-ca");
    let ca_untrusted = TestPki::new("untrusted-opt-ca");
    let server = ca_trusted.issue_server("localhost");
    let valid_client = ca_trusted.issue_client(
        "opt-client",
        Some("spiffe://cluster.local/ns/ml/sa/opt"),
        None,
    );
    let wrong_ca_client = ca_untrusted.issue_client("rogue-opt", None, None);

    let BuiltServerConfig {
        config: cfg,
        verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        std::slice::from_ref(&ca_trusted.ca_pem),
        Some(TlsClientAuthMode::Optional),
    )
    .expect("build mTLS optional config");
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca_trusted.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let (addr, handle) = spawn_mtls_test_server(
        RustlsConfig::from_config(cfg),
        validation,
        Some(TlsClientAuthMode::Optional),
    );

    let (status, body) = https_whoami(addr, &ca_trusted.ca_cert, None)
        .await
        .expect("optional mode must allow unauthenticated clients");
    assert_eq!(status, 200);
    assert_eq!(body["authenticated"], json!(false));

    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, Some(&wrong_ca_client))
            .await
            .is_err(),
        "optional mode must still reject a client cert signed by an untrusted CA"
    );

    let (status, body) = https_whoami(addr, &ca_trusted.ca_cert, Some(&valid_client))
        .await
        .expect("optional mode attaches identity for valid cert");
    assert_eq!(status, 200);
    assert_eq!(body["authenticated"], json!(true));
    assert_eq!(
        body["spiffe_uri"],
        json!("spiffe://cluster.local/ns/ml/sa/opt")
    );

    handle.shutdown();
}

#[tokio::test]
async fn mtls_supports_multiple_client_ca_bundles() {
    let ca1 = TestPki::new("multi-ca-1");
    let ca2 = TestPki::new("multi-ca-2");
    let ca3 = TestPki::new("multi-ca-untrusted");
    let server = ca1.issue_server("localhost");
    let client1 = ca1.issue_client("c1", None, None);
    let client2 = ca2.issue_client("c2", None, None);
    let client3 = ca3.issue_client("c3", None, None);

    let cas = vec![ca1.ca_pem.clone(), ca2.ca_pem.clone()];
    let BuiltServerConfig {
        config: cfg,
        verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        &cas,
        None, // defaults to Required
    )
    .expect("build multi-CA config");
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(&cas).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let (addr, handle) = spawn_mtls_test_server(
        RustlsConfig::from_config(cfg),
        validation,
        Some(TlsClientAuthMode::Required),
    );

    let (s1, b1) = https_whoami(addr, &ca1.ca_cert, Some(&client1))
        .await
        .expect("CA1 client passes");
    assert_eq!(s1, 200);
    assert!(b1["subject"].as_str().is_some_and(|s| s.contains("CN=c1")));

    let (s2, b2) = https_whoami(addr, &ca1.ca_cert, Some(&client2))
        .await
        .expect("CA2 client passes");
    assert_eq!(s2, 200);
    assert!(b2["subject"].as_str().is_some_and(|s| s.contains("CN=c2")));

    assert!(
        https_whoami(addr, &ca1.ca_cert, Some(&client3))
            .await
            .is_err(),
        "untrusted CA3 client must be rejected"
    );

    handle.shutdown();
}

#[tokio::test]
async fn mtls_hot_reload_rotates_client_ca_and_server_cert_under_auto_reload() {
    let dir = TempDir::new().expect("temp dir");
    let ca1 = TestPki::new("reload-ca-1");
    let ca2 = TestPki::new("reload-ca-2");
    let server1 = ca1.issue_server("localhost");
    let server2 = ca2.issue_server("localhost");
    let client1 = ca1.issue_client("client-one", None, None);
    let client2 = ca2.issue_client("client-two", None, None);

    let cert_path = dir.path().join("server.crt");
    let key_path = dir.path().join("server.key");
    let ca_path = dir.path().join("client-ca.pem");
    std::fs::write(&cert_path, &server1.cert_pem).expect("write cert1");
    std::fs::write(&key_path, &server1.key_pem).expect("write key1");
    std::fs::write(&ca_path, &ca1.ca_pem).expect("write ca1");

    let BuiltServerConfig {
        config: initial_cfg,
        verifier,
    } = build_server_config(
        &server1.cert_pem,
        &server1.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
        Some(TlsClientAuthMode::Required),
    )
    .expect("initial config");
    let rustls_config = RustlsConfig::from_config(initial_cfg);
    let initial_digest = bundle_digest(
        &server1.cert_pem,
        &server1.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
    );
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca1.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let reloader = Arc::new(TlsReloader::new(
        TlsFiles {
            cert: cert_path.clone(),
            key: key_path.clone(),
            client_cas: vec![ca_path.clone()],
        },
        Some(TlsClientAuthMode::Required),
        rustls_config.clone(),
        Arc::clone(&validation),
        initial_digest,
    ));

    let watch_handle = Arc::clone(&reloader)
        .start_watching()
        .expect("start TLS auto reload");
    let (addr, server_handle) =
        spawn_mtls_test_server(rustls_config, validation, Some(TlsClientAuthMode::Required));

    let (status, _) = https_whoami(addr, &ca1.ca_cert, Some(&client1))
        .await
        .expect("CA1 client passes initially");
    assert_eq!(status, 200);
    assert!(
        https_whoami(addr, &ca1.ca_cert, Some(&client2))
            .await
            .is_err(),
        "CA2 client must fail initially"
    );

    assert_eq!(reloader.reload(), Ok(false));

    rotate_file(&ca_path, &ca2.ca_pem);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok((200, body)) = https_whoami(addr, &ca1.ca_cert, Some(&client2)).await {
            assert!(body["subject"]
                .as_str()
                .is_some_and(|s| s.contains("CN=client-two")));
            break;
        }
        assert!(
            Instant::now() < deadline,
            "rotated client CA did not take effect within 10s"
        );
        time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        https_whoami(addr, &ca1.ca_cert, Some(&client1))
            .await
            .is_err(),
        "retired CA1 client must be rejected after CA rotation"
    );

    rotate_file(&ca_path, b"corrupt-pem-data");
    assert!(reloader.reload().is_err());
    let (status, _) = https_whoami(addr, &ca1.ca_cert, Some(&client2))
        .await
        .expect("corrupt reload must preserve active CA2 config");
    assert_eq!(status, 200);

    rotate_file(&ca_path, &ca2.ca_pem);
    let mut two_keys = server1.key_pem.clone();
    two_keys.extend_from_slice(&server2.key_pem);
    rotate_file(&key_path, &two_keys);
    assert!(reloader
        .reload()
        .expect_err("two-key file must fail reload")
        .contains("2 private keys"));
    let (status, _) = https_whoami(addr, &ca1.ca_cert, Some(&client2))
        .await
        .expect("two-key reload failure must preserve active server1+CA2 config");
    assert_eq!(status, 200);

    rotate_file(&cert_path, &server2.cert_pem);
    rotate_file(&key_path, &server2.key_pem);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        // Verify server certificate against CA2 ONLY (proving the rotated server cert is served).
        if let Ok((200, _)) = https_whoami(addr, &ca2.ca_cert, Some(&client2)).await {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "rotated server cert/key did not take effect within 10s"
        );
        time::sleep(Duration::from_millis(50)).await;
    }

    watch_handle.abort();
    server_handle.shutdown();
}

/// A connection starts with 65,535 bytes. Only a stream-zero WINDOW_UPDATE adds to it.
fn http2_connection_window(mut io: impl Read + Write) -> u32 {
    io.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0")
        .unwrap();
    loop {
        let mut header = [0; 9];
        io.read_exact(&mut header).unwrap();
        let len = u32::from_be_bytes([0, header[0], header[1], header[2]]);
        let mut payload = vec![0; len as usize];
        io.read_exact(&mut payload).unwrap();
        if header[3] == 0x08 {
            assert_eq!(&header[5..], &[0; 4]);
            return 65_535 + u32::from_be_bytes(payload.try_into().unwrap());
        }
        assert_eq!(header[3], 0x04, "expected SETTINGS before WINDOW_UPDATE");
    }
}

/// Exercise both production builders with prior knowledge and TLS ALPN.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http2_connection_window_on_http_and_https() {
    use crate::server::{bind_listeners, serve_listeners, GatewayApps, ListenerServeMode};

    let ca = TestPki::new("test-ca");
    let cert = ca.issue_server("localhost");
    let mut connector = SslConnector::builder(SslMethod::tls()).unwrap();
    connector.cert_store_mut().add_cert(ca.ca_cert).unwrap();
    connector.set_alpn_protos(b"\x02h2").unwrap();
    let connector = connector.build();
    for override_bytes in [None, Some(8 * 1024 * 1024)] {
        for tls in [false, true] {
            let config = RouterConfig {
                http2_connection_window_bytes: override_bytes,
                server_cert: tls.then(|| cert.cert_pem.clone()),
                server_key: tls.then(|| cert.key_pem.clone()),
                ..RouterConfig::default()
            };
            let listeners = bind_listeners("127.0.0.1:0".parse().unwrap(), None).unwrap();
            let addr = listeners.data.local_addr().unwrap();
            let handle = HttpsListenerHandle::new();
            let mode = match build_rustls_config_from_router(&config).unwrap() {
                Some(state) => ListenerServeMode::Https {
                    tls_state: state.listener,
                    handle: handle.clone(),
                },
                None => ListenerServeMode::Http(Default::default()),
            };
            let apps = GatewayApps {
                data: Router::new(),
                admin: None,
            };
            let (server, _) = serve_listeners(
                listeners,
                apps,
                mode,
                ListenerServeMode::Http(Default::default()),
                &config,
            )
            .unwrap();
            let mut tasks = JoinSet::new();
            tasks.spawn(server);
            let check_window = |addr: SocketAddr| {
                let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).unwrap();
                tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let window = if tls {
                    let stream = connector.connect("localhost", tcp).unwrap();
                    assert_eq!(
                        stream.ssl().selected_alpn_protocol(),
                        Some(b"h2".as_slice())
                    );
                    http2_connection_window(stream)
                } else {
                    http2_connection_window(tcp)
                };
                assert_eq!(
                    window,
                    override_bytes.unwrap_or(1024 * 1024),
                    "TLS enabled: {tls}"
                );
            };
            check_window(addr);
            tasks.shutdown().await;

            #[cfg(feature = "gateway-api")]
            {
                use crate::gateway_api::listeners::{
                    ListenerBinding, ListenerManager, ListenerProtocol, ListenerSetConfig,
                    PemKeyPair, SniTableConfig,
                };

                let settings = ListenerSetConfig {
                    http2_connection_window_bytes: override_bytes,
                    bind_ip: addr.ip(),
                    ..ListenerSetConfig::default()
                };
                let manager = ListenerManager::new(Router::new(), settings);
                let protocol = if tls {
                    ListenerProtocol::Https(SniTableConfig {
                        default: Some(PemKeyPair {
                            cert_pem: cert.cert_pem.clone(),
                            key_pem: cert.key_pem.clone(),
                        }),
                        ..SniTableConfig::default()
                    })
                } else {
                    ListenerProtocol::Http
                };
                manager
                    .reconcile(vec![ListenerBinding { port: 0, protocol }])
                    .await
                    .unwrap();
                check_window(manager.active_addr(0).await.unwrap());
                manager.shutdown_all().await;
            }
        }
    }
}

fn open_tls_stream(
    addr: SocketAddr,
    server_ca: &X509,
    client: Option<&IssuedCert>,
) -> BufReader<openssl::ssl::SslStream<TcpStream>> {
    let mut connector = SslConnector::builder(SslMethod::tls()).expect("connector");
    connector.set_verify(SslVerifyMode::PEER);
    connector
        .cert_store_mut()
        .add_cert(server_ca.clone())
        .expect("add ca");
    if let Some(client) = client {
        connector
            .set_certificate(&client.cert)
            .expect("client cert");
        let pkey = PKey::private_key_from_pem(&client.key_pem).expect("pkey");
        connector.set_private_key(&pkey).expect("client key");
    }
    let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).expect("tcp");
    tcp.set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    tcp.set_write_timeout(Some(Duration::from_secs(3)))
        .expect("write timeout");
    BufReader::new(
        connector
            .build()
            .connect("localhost", tcp)
            .expect("tls connect"),
    )
}

fn keepalive_get_status(
    reader: &mut BufReader<openssl::ssl::SslStream<TcpStream>>,
) -> (u16, String) {
    reader
        .get_mut()
        .write_all(b"GET /whoami HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
        .expect("write request");
    reader.get_mut().flush().expect("flush request");
    let (status, headers, _body) = read_http1_response(reader).expect("read complete response");
    (status, headers)
}

#[tokio::test]
async fn mtls_keepalive_add_only_rotation_stays_open_and_revocation_returns_421() {
    let dir = TempDir::new().expect("temp dir");
    let ca1 = TestPki::new("ka-evict-ca-1");
    let ca2 = TestPki::new("ka-evict-ca-2");
    let server = ca1.issue_server("localhost");
    let client1 = ca1.issue_client("ka-client-1", None, None);

    let cert_path = dir.path().join("server.crt");
    let key_path = dir.path().join("server.key");
    let ca_path = dir.path().join("client-ca.pem");
    std::fs::write(&cert_path, &server.cert_pem).expect("write cert");
    std::fs::write(&key_path, &server.key_pem).expect("write key");
    std::fs::write(&ca_path, &ca1.ca_pem).expect("write ca1");

    let mut ca1_and_ca2 = ca1.ca_pem.clone();
    ca1_and_ca2.extend_from_slice(&ca2.ca_pem);

    let BuiltServerConfig {
        config: initial_cfg,
        verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
        Some(TlsClientAuthMode::Required),
    )
    .expect("initial required config");
    let rustls_config = RustlsConfig::from_config(initial_cfg);
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca1.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let reloader = Arc::new(TlsReloader::new(
        TlsFiles {
            cert: cert_path.clone(),
            key: key_path.clone(),
            client_cas: vec![ca_path.clone()],
        },
        Some(TlsClientAuthMode::Required),
        rustls_config.clone(),
        Arc::clone(&validation),
        bundle_digest(
            &server.cert_pem,
            &server.key_pem,
            std::slice::from_ref(&ca1.ca_pem),
        ),
    ));
    let (addr, server_handle) =
        spawn_mtls_test_server(rustls_config, validation, Some(TlsClientAuthMode::Required));

    let ca1_cert = ca1.ca_cert.clone();
    let ca1_and_ca2_clone = ca1_and_ca2.clone();
    let ca2_pem = ca2.ca_pem.clone();
    let client1_cert = IssuedCert {
        cert: client1.cert.clone(),
        cert_pem: client1.cert_pem.clone(),
        key_pem: client1.key_pem.clone(),
    };
    let ca_path_clone = ca_path.clone();
    let reloader_clone = Arc::clone(&reloader);
    task::spawn_blocking(move || {
        let mut stream = open_tls_stream(addr, &ca1_cert, Some(&client1_cert));
        assert_eq!(keepalive_get_status(&mut stream).0, 200);

        rotate_file(&ca_path_clone, &ca1_and_ca2_clone);
        assert_eq!(reloader_clone.reload(), Ok(true));
        assert_eq!(
            keepalive_get_status(&mut stream).0,
            200,
            "add-only CA rotation [A] -> [A, B] must preserve valid keep-alive connections"
        );

        rotate_file(&ca_path_clone, &ca2_pem);
        assert_eq!(reloader_clone.reload(), Ok(true));
        let (status, headers) = keepalive_get_status(&mut stream);
        assert_eq!(
            status, 421,
            "stale keep-alive connection must be evicted with 421 after CA removal"
        );
        assert!(
            headers.contains("connection: close"),
            "421 response must carry Connection: close; got: {headers}"
        );
    })
    .await
    .expect("required keep-alive task");
    server_handle.shutdown();

    rotate_file(&ca_path, &ca1.ca_pem);
    let BuiltServerConfig {
        config: opt_cfg,
        verifier: opt_verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
        Some(TlsClientAuthMode::Optional),
    )
    .expect("initial optional config");
    let opt_rustls = RustlsConfig::from_config(opt_cfg);
    let opt_validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca1.ca_pem)).expect("ca digest"),
        verifier: opt_verifier.expect("verifier"),
    }));
    let opt_reloader = Arc::new(TlsReloader::new(
        TlsFiles {
            cert: cert_path,
            key: key_path,
            client_cas: vec![ca_path.clone()],
        },
        Some(TlsClientAuthMode::Optional),
        opt_rustls.clone(),
        Arc::clone(&opt_validation),
        bundle_digest(
            &server.cert_pem,
            &server.key_pem,
            std::slice::from_ref(&ca1.ca_pem),
        ),
    ));
    let (opt_addr, opt_handle) = spawn_mtls_test_server(
        opt_rustls,
        opt_validation,
        Some(TlsClientAuthMode::Optional),
    );

    let ca1_cert = ca1.ca_cert.clone();
    let ca2_pem = ca2.ca_pem.clone();
    task::spawn_blocking(move || {
        let mut authed = open_tls_stream(opt_addr, &ca1_cert, Some(&client1));
        let mut unauthed = open_tls_stream(opt_addr, &ca1_cert, None);
        assert_eq!(keepalive_get_status(&mut authed).0, 200);
        assert_eq!(keepalive_get_status(&mut unauthed).0, 200);

        rotate_file(&ca_path, &ca1_and_ca2);
        assert_eq!(opt_reloader.reload(), Ok(true));
        assert_eq!(keepalive_get_status(&mut authed).0, 200);
        assert_eq!(keepalive_get_status(&mut unauthed).0, 200);

        rotate_file(&ca_path, &ca2_pem);
        assert_eq!(opt_reloader.reload(), Ok(true));

        let (authed_status, authed_headers) = keepalive_get_status(&mut authed);
        assert_eq!(
            authed_status, 421,
            "optional mode must still evict connections authenticated under a revoked CA"
        );
        assert!(authed_headers.contains("connection: close"));
        assert_eq!(
            keepalive_get_status(&mut unauthed).0,
            200,
            "optional mode keeps unauthenticated keep-alive connections open across CA rotation"
        );
    })
    .await
    .expect("optional keep-alive task");
    opt_handle.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mtls_http2_add_only_rotation_stays_open_and_revocation_returns_421_and_closes() {
    let dir = TempDir::new().expect("temp dir");
    let ca1 = TestPki::new("h2-ca-1");
    let ca2 = TestPki::new("h2-ca-2");
    let server = ca1.issue_server("localhost");
    let client1 = ca1.issue_client("h2-client-1", None, None);

    let cert_path = dir.path().join("server.crt");
    let key_path = dir.path().join("server.key");
    let ca_path = dir.path().join("client-ca.pem");
    std::fs::write(&cert_path, &server.cert_pem).expect("write cert");
    std::fs::write(&key_path, &server.key_pem).expect("write key");
    std::fs::write(&ca_path, &ca1.ca_pem).expect("write ca1");

    let mut ca1_and_ca2 = ca1.ca_pem.clone();
    ca1_and_ca2.extend_from_slice(&ca2.ca_pem);

    let BuiltServerConfig {
        config: initial_cfg,
        verifier,
    } = build_server_config(
        &server.cert_pem,
        &server.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
        Some(TlsClientAuthMode::Required),
    )
    .expect("initial h2 config");
    let rustls_config = RustlsConfig::from_config(initial_cfg);
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca1.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let reloader = Arc::new(TlsReloader::new(
        TlsFiles {
            cert: cert_path,
            key: key_path,
            client_cas: vec![ca_path.clone()],
        },
        Some(TlsClientAuthMode::Required),
        rustls_config.clone(),
        Arc::clone(&validation),
        bundle_digest(
            &server.cert_pem,
            &server.key_pem,
            std::slice::from_ref(&ca1.ca_pem),
        ),
    ));
    let (addr, server_handle, stop_stream_tx) = spawn_mtls_test_server_with_stream(
        rustls_config,
        validation,
        Some(TlsClientAuthMode::Required),
    );

    let mut identity_pem = client1.cert_pem.clone();
    identity_pem.extend_from_slice(&client1.key_pem);
    let client = crate::server::http_client_builder()
        .no_proxy()
        .tls_certs_only([reqwest::Certificate::from_pem(&ca1.ca_pem).expect("ca1 cert")])
        .identity(reqwest::Identity::from_pem(&identity_pem).expect("client1 identity"))
        .build()
        .expect("reqwest h2 mTLS client");
    let url = format!("https://{addr}/whoami");
    let stream_url = format!("https://{addr}/stream");
    let empty_url = format!("https://{addr}/empty");

    let resp1 = client.get(&url).send().await.expect("h2 req 1");
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(resp1.version(), Version::HTTP_2);
    let body1: Value = resp1.json().await.expect("body1 json");
    let peer_before = body1["peer"].as_str().expect("peer").to_owned();

    rotate_file(&ca_path, &ca1_and_ca2);
    assert_eq!(reloader.reload(), Ok(true));
    let resp2 = client.get(&url).send().await.expect("h2 req 2");
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(resp2.version(), Version::HTTP_2);
    let body2: Value = resp2.json().await.expect("body2 json");
    assert_eq!(
        body2["peer"].as_str(),
        Some(peer_before.as_str()),
        "add-only CA rotation must reuse the original HTTP/2 connection"
    );

    let mut active_stream = client
        .get(&stream_url)
        .send()
        .await
        .expect("open h2 stream");
    assert_eq!(active_stream.version(), Version::HTTP_2);
    assert_eq!(active_stream.status(), StatusCode::OK);
    assert!(
        active_stream
            .chunk()
            .await
            .expect("initial stream chunk")
            .is_some(),
        "concurrent H2 stream must be actively delivering chunks"
    );

    rotate_file(&ca_path, &ca2.ca_pem);
    assert_eq!(reloader.reload(), Ok(true));
    let resp3 = client.get(&url).send().await.expect("h2 req 3 gets 421");
    assert_eq!(resp3.status(), StatusCode::MISDIRECTED_REQUEST);
    assert_eq!(resp3.version(), Version::HTTP_2);
    assert!(
        resp3.headers().get(CONNECTION).is_none(),
        "HTTP/2 421 response must not emit Connection: close"
    );
    let body3 = resp3.text().await.expect("full 421 body");
    assert!(
        body3.contains("reconnect required"),
        "full 421 body must arrive even with concurrent H2 stream: {body3:?}"
    );
    assert!(
        active_stream
            .chunk()
            .await
            .expect("chunk after 421 under GOAWAY")
            .is_some(),
        "concurrent H2 stream must stay open through 421 under HTTP/2 GOAWAY"
    );
    let _ = stop_stream_tx.send(true);
    while active_stream
        .chunk()
        .await
        .expect("drain concurrent H2 stream cleanly to END_STREAM")
        .is_some()
    {}
    drop(active_stream);

    let deadline = time::Instant::now() + Duration::from_secs(5);
    loop {
        let attempt = time::timeout_at(deadline, client.get(&url).send())
            .await
            .expect("reconnect check timed out before stale H2 connection closed");
        match attempt {
            Err(_) => break,
            Ok(resp) => {
                assert!(
                    time::Instant::now() < deadline,
                    "pooled H2 connection stayed stuck returning {} instead of closing",
                    resp.status()
                );
                time::sleep(Duration::from_millis(25)).await;
            }
        }
    }
    drop(client);
    let drain_prior_deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < drain_prior_deadline && server_handle.active_connections() > 0 {
        time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        server_handle.active_connections(),
        0,
        "prior H2 connection must close before starting zero-window check"
    );

    // STALE_CONN_DRAIN_DEADLINE (1s) force-closes the server-side connection task at elapsed >=
    // 900ms.
    rotate_file(&ca_path, &ca1.ca_pem);
    assert_eq!(reloader.reload(), Ok(true));
    let zero_win_h2 = crate::server::http_client_builder()
        .no_proxy()
        .tls_certs_only([reqwest::Certificate::from_pem(&ca1.ca_pem).expect("ca1 cert")])
        .identity(reqwest::Identity::from_pem(&identity_pem).expect("client1 identity"))
        .http2_initial_stream_window_size(0)
        .timeout(Duration::from_secs(3))
        .build()
        .expect("zero-window h2 client");
    let z0 = zero_win_h2
        .get(&empty_url)
        .send()
        .await
        .expect("zero-window warmup");
    assert_eq!(z0.version(), Version::HTTP_2);
    assert_eq!(z0.status(), StatusCode::NO_CONTENT);
    assert_eq!(server_handle.active_connections(), 1);

    rotate_file(&ca_path, &ca2.ca_pem);
    assert_eq!(reloader.reload(), Ok(true));

    let started = Instant::now();
    let held_421 = zero_win_h2
        .get(&url)
        .send()
        .await
        .expect("zero-window 421 HEADERS");
    assert_eq!(held_421.version(), Version::HTTP_2);
    assert_eq!(held_421.status(), StatusCode::MISDIRECTED_REQUEST);

    let mut held_probes = Vec::new();
    let probe_deadline = time::Instant::now() + Duration::from_secs(3);
    loop {
        time::sleep(Duration::from_millis(50)).await;
        let attempt = time::timeout_at(probe_deadline, zero_win_h2.get(&url).send())
            .await
            .expect("zero-window GOAWAY probe timed out");
        match attempt {
            Ok(resp) => held_probes.push(resp),
            Err(_) => break,
        }
    }

    let mut server_closed_at = None;
    let close_deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < close_deadline {
        if server_handle.active_connections() == 0 {
            server_closed_at = Some(started.elapsed());
            break;
        }
        time::sleep(Duration::from_millis(50)).await;
    }
    let closed_elapsed = server_closed_at
        .expect("bounded fallback deadline must force-close stalled zero-window H2 connection");
    assert!(
        closed_elapsed >= Duration::from_millis(900),
        "zero-window connection closed too early ({closed_elapsed:?}); fallback deadline path not exercised"
    );
    assert!(
        held_421.text().await.is_err(),
        "unread 421 body must error after server force-closes stalled connection at deadline"
    );
    drop(held_probes);

    server_handle.shutdown();
}

#[tokio::test]
async fn mtls_keepalive_connection_survives_server_cert_only_rotation() {
    let dir = TempDir::new().expect("temp dir");
    let ca1 = TestPki::new("ka-srv-ca-1");
    let server1 = ca1.issue_server("localhost");
    let server2 = ca1.issue_server("localhost");
    let client1 = ca1.issue_client("ka-srv-client", None, None);

    let cert_path = dir.path().join("server.crt");
    let key_path = dir.path().join("server.key");
    let ca_path = dir.path().join("client-ca.pem");
    std::fs::write(&cert_path, &server1.cert_pem).expect("write cert1");
    std::fs::write(&key_path, &server1.key_pem).expect("write key1");
    std::fs::write(&ca_path, &ca1.ca_pem).expect("write ca1");

    let BuiltServerConfig {
        config: initial_cfg,
        verifier,
    } = build_server_config(
        &server1.cert_pem,
        &server1.key_pem,
        std::slice::from_ref(&ca1.ca_pem),
        Some(TlsClientAuthMode::Required),
    )
    .expect("initial config");
    let rustls_config = RustlsConfig::from_config(initial_cfg);
    let validation = active_validation(Some(ActiveClientValidation {
        digest: client_ca_digest(std::slice::from_ref(&ca1.ca_pem)).expect("ca digest"),
        verifier: verifier.expect("verifier"),
    }));
    let reloader = Arc::new(TlsReloader::new(
        TlsFiles {
            cert: cert_path.clone(),
            key: key_path.clone(),
            client_cas: vec![ca_path],
        },
        Some(TlsClientAuthMode::Required),
        rustls_config.clone(),
        Arc::clone(&validation),
        bundle_digest(
            &server1.cert_pem,
            &server1.key_pem,
            std::slice::from_ref(&ca1.ca_pem),
        ),
    ));
    let (addr, server_handle) =
        spawn_mtls_test_server(rustls_config, validation, Some(TlsClientAuthMode::Required));

    let ca1_cert = ca1.ca_cert.clone();
    task::spawn_blocking(move || {
        let mut stream = open_tls_stream(addr, &ca1_cert, Some(&client1));
        assert_eq!(keepalive_get_status(&mut stream).0, 200);

        rotate_file(&cert_path, &server2.cert_pem);
        rotate_file(&key_path, &server2.key_pem);
        assert_eq!(reloader.reload(), Ok(true));

        assert_eq!(
            keepalive_get_status(&mut stream).0,
            200,
            "server-cert-only rotation must not disrupt existing keep-alive mTLS connections"
        );
    })
    .await
    .expect("server-cert-only keep-alive task");
    server_handle.shutdown();
}
