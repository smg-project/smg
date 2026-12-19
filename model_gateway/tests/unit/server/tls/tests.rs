use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{ws::WebSocketUpgrade, ConnectInfo, Extension},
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
use smg_peer_tls::{
    testing::{
        bare_client, check_dates_ahead, lines, Authority, Issued, Pair, PlainFiles, GATEWAY, ROUTER,
    },
    Connector, Live, Reloaded, RETIRE_GRACE,
};
use tempfile::TempDir;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::mpsc,
};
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
        // The mode is what the check reads; the content is not a key (and
        // not shaped like one, for the pre-commit hook that looks for one).
        file.write_all(b"not a key\n").expect("write");
        std::fs::set_permissions(file.path(), std::fs::Permissions::from_mode(mode))
            .expect("set the mode");
        file
    }

    /// Counts the WARN events on this thread's subscriber.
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

    /// A file the gateway owns is shared by any group or other bit; a file
    /// another user owns is shared by group write or any other bit, not by
    /// group read (the way the gateway reads a secret volume's key).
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
        // The files below are the test's own, so every group or other bit counts.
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

/// Self-contained test PKI (CA + server + client certificates) generated in
/// memory with OpenSSL.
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

/// Spawns a live HTTPS test server using [`prepare_https_listener`] that echoes
/// back the `Option<Extension<ClientCertIdentity>>` and peer socket address on
/// `/whoami`, returns `204 No Content` on `/empty`, and streams chunks on
/// `/stream` until the returned gate flips to `true`.
fn spawn_mtls_test_server_with_stream(
    rustls_config: RustlsConfig,
    validation: ActiveValidation,
    client_auth: Option<TlsClientAuthMode>,
) -> (SocketAddr, HttpsListenerHandle, watch::Sender<bool>) {
    spawn_test_server_on(ListenerTlsState {
        rustls_config,
        active_validation: validation,
        client_auth,
        peer_rules: None,
    })
}

/// [`spawn_mtls_test_server_with_stream`] on a listener's whole TLS state.
fn spawn_test_server_on(
    tls_state: ListenerTlsState,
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
            "/echo",
            get(|upgrade: WebSocketUpgrade| async move {
                upgrade.on_upgrade(|mut socket| async move {
                    while let Some(Ok(message)) = socket.recv().await {
                        if socket.send(message).await.is_err() {
                            break;
                        }
                    }
                })
            }),
        )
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
        tls_state,
        timeouts: ConnectionTimeouts::disabled(),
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

/// Spawns a live HTTPS test server using [`prepare_https_listener`].
fn spawn_mtls_test_server(
    rustls_config: RustlsConfig,
    validation: ActiveValidation,
    client_auth: Option<TlsClientAuthMode>,
) -> (SocketAddr, HttpsListenerHandle) {
    let (addr, handle, _stop_tx) =
        spawn_mtls_test_server_with_stream(rustls_config, validation, client_auth);
    (addr, handle)
}

/// Performs an HTTP/1.1 `GET /whoami` over TLS against `addr` on a blocking
/// thread, optionally presenting `client` and verifying the server against
/// `server_ca`. Returns `Ok((status, json_body))` or `Err(reason)` on TLS
/// handshake / transport failure.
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

    // Empty server cert
    assert!(build_server_config(b"", &server_a.key_pem, &[], None).is_err());
    // Invalid key
    assert!(build_server_config(&server_a.cert_pem, b"not a key", &[], None).is_err());
    // Multiple private keys in one PEM file must be rejected
    let mut two_keys = server_a.key_pem.clone();
    two_keys.extend_from_slice(&server_b.key_pem);
    let two_key_err = build_server_config(&server_a.cert_pem, &two_keys, &[], None)
        .err()
        .expect("two private keys in one PEM file must be rejected");
    assert!(
        two_key_err.contains("2 private keys"),
        "unexpected error: {two_key_err}"
    );
    // Mismatched cert/key
    assert!(build_server_config(&server_a.cert_pem, &server_b.key_pem, &[], None).is_err());
    // client_auth without CAs
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());
    // Empty client CA bundle
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[b"".to_vec()],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());
    // Garbage client CA bundle
    assert!(build_server_config(
        &server_a.cert_pem,
        &server_a.key_pem,
        &[b"-----BEGIN CERTIFICATE-----\nnotbase64\n-----END CERTIFICATE-----\n".to_vec()],
        Some(TlsClientAuthMode::Required)
    )
    .is_err());

    // Valid server-only, required (default + explicit), and optional configs:
    // TLS-only retains rustls session resumption; mTLS disables it.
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

    // 1. No client cert -> rejected
    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, None).await.is_err(),
        "missing client cert must be rejected under required mode"
    );

    // 2. Cert from untrusted CA -> rejected
    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, Some(&wrong_ca_client))
            .await
            .is_err(),
        "client cert signed by untrusted CA must be rejected"
    );

    // 3. Valid client cert -> 200 with exact ClientCertIdentity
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

    // 4. Two requests on the same keep-alive connection both observe the cached ClientCertIdentity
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

    // 1. No client cert -> 200 with authenticated=false
    let (status, body) = https_whoami(addr, &ca_trusted.ca_cert, None)
        .await
        .expect("optional mode must allow unauthenticated clients");
    assert_eq!(status, 200);
    assert_eq!(body["authenticated"], json!(false));

    // 2. Wrong CA cert -> still rejected!
    assert!(
        https_whoami(addr, &ca_trusted.ca_cert, Some(&wrong_ca_client))
            .await
            .is_err(),
        "optional mode must still reject a client cert signed by an untrusted CA"
    );

    // 3. Valid client cert -> 200 with identity attached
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

    // Initial state: CA1 client passes, CA2 client fails.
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

    // Unchanged reload is a no-op returning Ok(false).
    assert_eq!(reloader.reload(), Ok(false));

    // 1. Atomically rotate client CA file to CA2: watch reloads automatically without rebinding.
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
    // Old CA1 client must now be rejected immediately (session resumption disabled).
    assert!(
        https_whoami(addr, &ca1.ca_cert, Some(&client1))
            .await
            .is_err(),
        "retired CA1 client must be rejected after CA rotation"
    );

    // 2. Corrupt client CA and two-key server files both fail closed: active CA2 remains in force.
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

    // 3. Rotate server cert+key to server2 (signed by CA2).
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

/// Opens a persistent HTTP/1.1 TLS stream wrapped in a single [`BufReader`]
/// for keep-alive reuse tests.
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

/// Sends one HTTP/1.1 `GET /whoami` on an existing keep-alive TLS stream,
/// consumes the complete framed response body, and returns
/// `(status_code, raw_headers_lowercase)`.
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

    // 1. Required mode: [CA1] -> [CA1, CA2] keeps CA1 keep-alive connection at 200;
    //    then [CA1, CA2] -> [CA2] evicts it with 421 + Connection: close.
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

        // Add-only rotation [CA1] -> [CA1, CA2]: existing CA1 keep-alive connection stays 200.
        rotate_file(&ca_path_clone, &ca1_and_ca2_clone);
        assert_eq!(reloader_clone.reload(), Ok(true));
        assert_eq!(
            keepalive_get_status(&mut stream).0,
            200,
            "add-only CA rotation [A] -> [A, B] must preserve valid keep-alive connections"
        );

        // Removal rotation [CA1, CA2] -> [CA2]: CA1 connection evicted with 421 + Connection: close.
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

    // 2. Optional mode: [CA1] -> [CA1, CA2] keeps both authed & unauthed at 200;
    //    [CA1, CA2] -> [CA2] evicts authed with 421 while unauthed stays 200.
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
    let url = format!("https://localhost:{}/whoami", addr.port());
    let stream_url = format!("https://localhost:{}/stream", addr.port());
    let empty_url = format!("https://localhost:{}/empty", addr.port());

    // 1. Initial H2 request succeeds over HTTP/2.
    let resp1 = client.get(&url).send().await.expect("h2 req 1");
    assert_eq!(resp1.status(), StatusCode::OK);
    assert_eq!(resp1.version(), Version::HTTP_2);
    let body1: Value = resp1.json().await.expect("body1 json");
    let peer_before = body1["peer"].as_str().expect("peer").to_owned();

    // 2. Add-only CA rotation [CA1] -> [CA1, CA2]: existing H2 connection stays 200.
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

    // 3. Start a concurrent streaming HTTP/2 response on the SAME connection
    //    before revoking CA1 so active DATA frames are in flight when 421 fires.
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

    // 4. Removal rotation [CA1, CA2] -> [CA2]: new request gets full 421 (no
    //    Connection: close header per RFC 9113) while the concurrent stream
    //    continues cleanly under HTTP/2 GOAWAY until END_STREAM.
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

    // 5. Subsequent request on the same pooled client must NOT loop 421:
    //    GOAWAY closed the connection, forcing a fresh TLS handshake that fails
    //    against CA2. Bound each attempt with `timeout_at` so a stalled send
    //    fails the test instead of hanging or counting as a close.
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

    // 6. Zero-window H2 peer withholding DATA credit (holding all 421 responses
    //    alive unread so neither WINDOW_UPDATE nor RST_STREAM is ever sent):
    //    GOAWAY immediately refuses new streams, and STALE_CONN_DRAIN_DEADLINE
    //    (1s) force-closes the server-side connection task at elapsed >= 900ms.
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

        // Rotate ONLY server cert+key; client CA stays unchanged.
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

/// The configuration of a listener under the peer rules: the router's files
/// of `pair`, and `names` as the names of its clients.
fn peer_rule_config(pair: &Pair, names: &[&str]) -> RouterConfig {
    let files = pair.listener_files.files();
    let path = |path: &Path| path.to_string_lossy().into_owned();
    RouterConfig {
        server_cert_path: Some(path(&files.cert_chain).into()),
        server_key_path: Some(path(&files.private_key)),
        server_client_tls: Some(Box::new(crate::config::ServerClientTlsConfig {
            ca_paths: files.roots.iter().map(|root| path(root)).collect(),
            ca_certs: vec![pair.authority.root_pem.clone().into_bytes()],
            auth_mode: None,
        })),
        server_peer_rules: Some(Box::new(crate::config::PeerRules {
            names: names.iter().map(|name| (*name).to_string()).collect(),
            deny_list_path: files.deny_list.as_deref().map(path),
            allow_list_path: files.allow_list.as_deref().map(path),
        })),
        ..RouterConfig::default()
    }
}

/// A gateway that dials a router's HTTPS listener, the listener under the
/// peer rules with the gateway's name as its clients'.
fn gateway_and_router() -> Pair {
    let authority = Authority::new();
    let gateway = authority.issue(GATEWAY);
    let router = authority.issue(ROUTER);
    Pair::of(authority, gateway, router)
}

/// A client of the listener named `name`, on nobody's list yet: its
/// certificate, and its dial of the router over HTTP/1.1.
fn listener_client(pair: &Pair, name: &str) -> (Issued, PlainFiles) {
    let issued = pair.authority.issue(name);
    let files = PlainFiles::new(
        &pair.authority,
        &issued,
        &[&issued.serial, &pair.listener.serial],
    );
    (issued, files)
}

fn http1_dial(files: &PlainFiles) -> Connector {
    files
        .trust()
        .connector(Names::one_of([ROUTER]).expect("names"), &[b"http/1.1"])
        .expect("a connector")
}

type PeerRuleStream = tokio_rustls::client::TlsStream<tokio::net::TcpStream>;

/// One connection of `dial` to the listener at `addr`, where the handshake
/// passes on the client's side.
async fn peer_rule_connect(
    addr: SocketAddr,
    dial: &Connector,
) -> io::Result<(PeerRuleStream, Live)> {
    let tcp = tokio::net::TcpStream::connect(addr).await?;
    dial.connect(tcp).await
}

/// `GET path` on `stream`, and what comes back until the listener closes
/// the connection. `None` when it closes with no answer: a TLS 1.3 client
/// learns of a refused handshake so.
async fn peer_rule_get(stream: &mut PeerRuleStream, path: &str) -> Option<(u16, Value)> {
    let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.ok()?;
    let mut answer = Vec::new();
    let _ = time::timeout(Duration::from_secs(5), stream.read_to_end(&mut answer)).await;
    parse_http_json_response(&answer).ok()
}

/// Whether the listener ends `stream` within the limit: the read side
/// comes to its end, or fails.
async fn peer_rule_closed(stream: &mut PeerRuleStream) -> bool {
    let mut sink = [0_u8; 4096];
    time::timeout(Duration::from_secs(5), async {
        loop {
            match stream.read(&mut sink).await {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
        }
    })
    .await
    .is_ok()
}

/// Under the peer rules the listener serves a client by its chain, its
/// serial number and its URI name: the gateway is served and its request
/// carries its identity, and a client of another role, one that is not on
/// the allow list, one of another authority and one with no certificate
/// are refused at the handshake.
#[tokio::test]
async fn a_gateway_peer_without_the_gateway_role_is_refused() {
    let pair = gateway_and_router();
    let (engine, engine_files) = listener_client(&pair, "spiffe://example/engine/org/model-a");
    let (_unlisted, unlisted_files) = listener_client(&pair, GATEWAY);
    let foreign = Authority::new().issue(GATEWAY);
    let foreign_files = PlainFiles::new(
        &pair.authority,
        &foreign,
        &[&foreign.serial, &pair.listener.serial],
    );
    // The engine and the stranger's gateway are on the allow list: the one
    // is refused by its name alone, the other by its chain.
    pair.listener_files.put(
        "allow.txt",
        &lines(&[&pair.dialer.serial, &engine.serial, &foreign.serial]),
    );
    let prepared = build_rustls_config_from_router(&peer_rule_config(&pair, &[GATEWAY]))
        .expect("the files read")
        .expect("a listener under TLS");
    assert!(
        prepared.reloader.is_none(),
        "the rules watch their own files"
    );
    assert!(prepared.peer_trust.is_some());
    let (addr, handle, _stop) = spawn_test_server_on(prepared.listener);

    let (mut stream, _live) = peer_rule_connect(addr, &http1_dial(&pair.dialer_files))
        .await
        .expect("the gateway's handshake");
    let (status, body) = peer_rule_get(&mut stream, "/whoami")
        .await
        .expect("the gateway is served");
    assert_eq!(status, 200);
    assert_eq!(body["authenticated"], true);
    assert_eq!(body["spiffe_uri"], GATEWAY);

    for (case, files) in [
        ("another role", &engine_files),
        ("not on the allow list", &unlisted_files),
        ("another authority", &foreign_files),
    ] {
        match peer_rule_connect(addr, &http1_dial(files)).await {
            Err(_) => {}
            Ok((mut stream, _live)) => {
                assert_eq!(peer_rule_get(&mut stream, "/whoami").await, None, "{case}");
            }
        }
    }
    let bare = tokio_rustls::TlsConnector::from(bare_client());
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .expect("a TCP connection");
    if let Ok(mut stream) = bare.connect(smg_peer_tls::testing::any_name(), tcp).await {
        let mut byte = [0_u8; 1];
        let read = time::timeout(Duration::from_secs(5), stream.read(&mut byte)).await;
        assert!(
            !matches!(read, Ok(Ok(read)) if read > 0),
            "a client with no certificate is answered"
        );
    }
    handle.shutdown();
}

/// A client whose serial number goes on the deny list loses its
/// connections at once, the one with an answer in flight and the idle one,
/// and connects no more. A client that still passes keeps its connection.
#[tokio::test]
async fn a_denied_client_loses_its_connection_to_the_listener() {
    let pair = gateway_and_router();
    let (second, second_files) = listener_client(&pair, GATEWAY);
    pair.listener_files
        .put("allow.txt", &lines(&[&pair.dialer.serial, &second.serial]));
    let prepared = build_rustls_config_from_router(&peer_rule_config(&pair, &[GATEWAY]))
        .expect("the files read")
        .expect("a listener under TLS");
    let trust = prepared.peer_trust.clone().expect("the rules' files");
    let (addr, handle, _stop) = spawn_test_server_on(prepared.listener);

    let denied = http1_dial(&pair.dialer_files);
    let (mut streaming, _streaming_live) = peer_rule_connect(addr, &denied)
        .await
        .expect("the gateway's handshake");
    streaming
        .write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .expect("a request");
    let mut first = [0_u8; 64];
    let read = time::timeout(Duration::from_secs(5), streaming.read(&mut first))
        .await
        .expect("the answer starts")
        .expect("a read");
    assert!(read > 0, "the stream is being served");
    let (mut idle, _idle_live) = peer_rule_connect(addr, &denied)
        .await
        .expect("a second connection");
    let (mut kept, _kept_live) = peer_rule_connect(addr, &http1_dial(&second_files))
        .await
        .expect("the other gateway's handshake");
    // Each connection is on the listener's list once its handshake is done
    // on the listener's side, which a client sees no sign of.
    let listed = Instant::now() + Duration::from_secs(5);
    while trust.live_connections() < 3 {
        assert!(Instant::now() < listed, "the connections are not listed");
        time::sleep(Duration::from_millis(10)).await;
    }

    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert!(matches!(
        trust.reload(),
        Reloaded::Changed { closed: 2, .. }
    ));
    assert!(
        peer_rule_closed(&mut streaming).await,
        "the answer in flight"
    );
    assert!(peer_rule_closed(&mut idle).await, "the idle connection");

    match peer_rule_connect(addr, &denied).await {
        Err(_) => {}
        Ok((mut stream, _live)) => {
            assert_eq!(peer_rule_get(&mut stream, "/whoami").await, None);
        }
    }
    let (status, body) = peer_rule_get(&mut kept, "/whoami")
        .await
        .expect("the other gateway is served");
    assert_eq!(status, 200);
    assert_eq!(body["spiffe_uri"], GATEWAY);
    handle.shutdown();
}

/// A client whose certificate runs out of date is not cut off: one that
/// renewed in time holds another certificate by then. Its connections take
/// no new request, so the idle one closes, and the answer in flight goes
/// on. A connection still open when its time to finish is over is closed,
/// and the client connects again with the certificate it holds.
#[tokio::test]
async fn a_client_whose_certificate_ran_out_of_date_keeps_its_answer_and_dials_again() {
    // The certificates of a pair are good for an hour.
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let pair = gateway_and_router();
    let prepared = build_rustls_config_from_router(&peer_rule_config(&pair, &[GATEWAY]))
        .expect("the files read")
        .expect("a listener under TLS");
    let trust = prepared.peer_trust.clone().expect("the rules' files");
    let (addr, handle, _stop) = spawn_test_server_on(prepared.listener);

    let dial = http1_dial(&pair.dialer_files);
    let (mut streaming, _streaming_live) = peer_rule_connect(addr, &dial)
        .await
        .expect("the gateway's handshake");
    streaming
        .write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .expect("a request");
    let mut chunks = [0_u8; 4096];
    let read = time::timeout(Duration::from_secs(5), streaming.read(&mut chunks))
        .await
        .expect("the answer starts")
        .expect("a read");
    assert!(read > 0, "the stream is being served");
    let (mut idle, _idle_live) = peer_rule_connect(addr, &dial)
        .await
        .expect("a second connection");
    let listed = Instant::now() + Duration::from_secs(5);
    while trust.live_connections() < 2 {
        assert!(Instant::now() < listed, "the connections are not listed");
        time::sleep(Duration::from_millis(10)).await;
    }

    check_dates_ahead(&trust, OUT_OF_DATE);
    assert!(peer_rule_closed(&mut idle).await, "the idle connection");
    // What the answer had sent by now is read off, so the next read is of
    // a chunk sent after the connection was retired.
    time::sleep(Duration::from_millis(50)).await;
    let _ = streaming.read(&mut chunks).await.expect("a read");
    let read = time::timeout(Duration::from_secs(5), streaming.read(&mut chunks))
        .await
        .expect("the answer goes on")
        .expect("a read");
    assert!(read > 0, "the answer in flight ended with the retirement");

    // The answer is still in flight when its time to finish is over.
    check_dates_ahead(&trust, OUT_OF_DATE + RETIRE_GRACE);
    assert!(
        peer_rule_closed(&mut streaming).await,
        "the answer in flight"
    );

    let (mut again, _again_live) = peer_rule_connect(addr, &dial)
        .await
        .expect("a new connection");
    let (status, body) = peer_rule_get(&mut again, "/whoami")
        .await
        .expect("the gateway is served again");
    assert_eq!(status, 200);
    assert_eq!(body["spiffe_uri"], GATEWAY);
    handle.shutdown();
}

/// A connection upgraded to a WebSocket leaves the task that served it:
/// the task of the upgrade holds the stream from then on. The client keeps
/// its place on the listener's list all the same, and loses the upgraded
/// connection once it passes no more.
#[tokio::test]
async fn a_denied_client_loses_its_upgraded_connection_too() {
    let pair = gateway_and_router();
    let prepared = build_rustls_config_from_router(&peer_rule_config(&pair, &[GATEWAY]))
        .expect("the files read")
        .expect("a listener under TLS");
    let trust = prepared.peer_trust.clone().expect("the rules' files");
    let (addr, handle, _stop) = spawn_test_server_on(prepared.listener);

    let (mut stream, _live) = peer_rule_connect(addr, &http1_dial(&pair.dialer_files))
        .await
        .expect("the gateway's handshake");
    stream
        .write_all(
            b"GET /echo HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\n\
              Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
              Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        )
        .await
        .expect("a request");
    // The answer's head, to its blank line.
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let byte = time::timeout(Duration::from_secs(5), stream.read_u8())
            .await
            .expect("the answer's head")
            .expect("a read");
        head.push(byte);
    }
    assert!(
        head.starts_with(b"HTTP/1.1 101"),
        "{}",
        String::from_utf8_lossy(&head)
    );
    // One text frame each way: the task of the upgrade serves the
    // connection. A client masks its frames, and a key of zeros leaves the
    // bytes as they are.
    stream
        .write_all(&[0x81, 0x84, 0, 0, 0, 0, b'p', b'i', b'n', b'g'])
        .await
        .expect("a frame");
    let mut echoed = [0_u8; 6];
    time::timeout(Duration::from_secs(5), stream.read_exact(&mut echoed))
        .await
        .expect("the echo")
        .expect("a read");
    assert_eq!(echoed, [0x81, 0x04, b'p', b'i', b'n', b'g']);
    assert_eq!(
        trust.live_connections(),
        1,
        "the upgraded connection keeps its place on the list"
    );

    pair.listener_files
        .put("deny.txt", &lines(&[&pair.dialer.serial]));
    assert!(matches!(
        trust.reload(),
        Reloaded::Changed { closed: 1, .. }
    ));
    assert!(
        peer_rule_closed(&mut stream).await,
        "the upgraded connection"
    );
    handle.shutdown();
}

/// Without a name for its clients the listener is not under the rules, and
/// files that do not read refuse the start.
#[test]
fn the_listener_is_under_the_rules_only_with_all_of_them() {
    let pair = gateway_and_router();
    let mut config = peer_rule_config(&pair, &[]);
    assert!(config.listener_peer_tls().is_none());
    assert!(build_peer_rule_listener(&config)
        .expect("nothing to read")
        .is_none());

    config = peer_rule_config(&pair, &[GATEWAY]);
    config.server_key_path = Some(
        pair.listener_files
            .path("no-key.pem")
            .to_string_lossy()
            .into_owned(),
    );
    let Err(reason) = build_rustls_config_from_router(&config) else {
        panic!("a listener without its key starts");
    };
    assert!(
        reason.starts_with("the TLS files of the HTTPS listener: "),
        "{reason}"
    );
    assert!(reason.contains("no-key.pem"), "{reason}");
}
