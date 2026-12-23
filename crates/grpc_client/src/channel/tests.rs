mod credentials;
#[cfg(feature = "engine-port")]
mod policy;

use std::{
    future::{poll_fn, Future},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll},
    time::Duration,
};

use http_body::Frame;
use smg_worker::worker::{EngineDial, TransportState};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream},
    net::{TcpListener, TcpStream},
    task::coop::{consume_budget, has_budget_remaining},
};
use tonic::codegen::{http, Body as _, Bytes, Service};

use super::{
    bearer,
    connection::{
        drive, open, spent_clock_waker, Connection, End, CLOCK_POLLS, CONNECTION_WINDOW,
        KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, STREAM_WINDOW,
    },
    dial_failure_without_peer, is_keep_alive_timeout, is_transport_failure,
    normalize_grpc_endpoint, testing, BoxError, Channel, RecvBody, DEFAULT_CONNECT_TIMEOUT,
};
use crate::{tokenspeed_proto, NoopTraceInjector, TokenSpeedSchedulerClient};

#[test]
fn default_connect_timeout_is_below_the_kernel_syn_ceiling() {
    // The point of the default is to beat the ~127s kernel SYN timeout
    // (tcp_syn_retries=6); if it ever grows past that it stops doing its job.
    assert!(DEFAULT_CONNECT_TIMEOUT < Duration::from_secs(127));
}

#[test]
fn an_endpoint_without_a_plain_http_origin_is_refused_before_any_dial() {
    for endpoint in ["grpcs://worker:8443", "https://worker:8443", "worker:8080"] {
        let refused = Channel::unconnected(endpoint, DEFAULT_CONNECT_TIMEOUT);
        assert!(refused.is_err(), "{endpoint}");
    }
    assert!(Channel::unconnected("grpc://worker:8080", DEFAULT_CONNECT_TIMEOUT).is_ok());
    assert!(Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).is_ok());
    // The refusal names the peer as host:port, not the endpoint whole.
    let refused = Channel::unconnected("grpcs://user:secret@worker:8443", DEFAULT_CONNECT_TIMEOUT)
        .err()
        .expect("a TLS endpoint is refused")
        .to_string();
    assert!(refused.starts_with("worker:8443: "), "{refused}");
    assert!(
        !refused.contains("secret"),
        "the refusal carries the userinfo: {refused}"
    );
    let default_port = Channel::unconnected("grpcs://worker", DEFAULT_CONNECT_TIMEOUT)
        .err()
        .expect("default https port")
        .to_string();
    assert!(default_port.starts_with("worker:443: "), "{default_port}");
}

#[test]
fn grpc_tls_config_validates_pem_and_sni_without_leaking_key_material() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};

    use super::GrpcTlsConfig;

    assert!(GrpcTlsConfig::from_pem(&[], None).is_err());
    assert!(GrpcTlsConfig::from_pem(&[Vec::new()], None).is_err());
    assert!(GrpcTlsConfig::from_pem(&[b"not a pem".to_vec()], None).is_err());

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.self_signed(&ca_key).expect("ca cert");
    let ca_pem = ca_cert.pem().into_bytes();
    let issuer = Issuer::new(ca_params, ca_key);

    let cfg = GrpcTlsConfig::from_pem(std::slice::from_ref(&ca_pem), None).expect("ca only");
    assert_eq!(format!("{cfg:?}"), "GrpcTlsConfig");
    assert!(cfg.clone().with_sni_hostname("engine.internal").is_ok());
    assert!(cfg.clone().with_sni_hostname("127.0.0.1").is_err());
    assert!(cfg.with_sni_hostname("bad host!").is_err());

    let marker = "TOP_SECRET_KEY_BYTES_12345";
    let begin_key = concat!("-----BEGIN ", "PRIVATE KEY-----");
    let end_key = concat!("-----END ", "PRIVATE KEY-----");
    let bad_key = format!("{}\n{begin_key}\n{marker}\n{end_key}\n", ca_cert.pem());
    let err = GrpcTlsConfig::from_pem(std::slice::from_ref(&ca_pem), Some(bad_key.as_bytes()))
        .expect_err("malformed private key")
        .to_string();
    assert!(!err.contains(marker), "error leaked key bytes: {err}");

    let leaf_key = KeyPair::generate().expect("leaf key");
    let other_key = KeyPair::generate().expect("other key");
    let leaf_cert = CertificateParams::default()
        .signed_by(&leaf_key, &issuer)
        .expect("leaf cert");

    // Cert without private key.
    assert!(GrpcTlsConfig::from_pem(
        std::slice::from_ref(&ca_pem),
        Some(leaf_cert.pem().as_bytes())
    )
    .is_err());
    // Private key without cert.
    assert!(GrpcTlsConfig::from_pem(
        std::slice::from_ref(&ca_pem),
        Some(leaf_key.serialize_pem().as_bytes()),
    )
    .is_err());
    // Mismatched cert and key.
    let mismatch = format!("{}{}", leaf_cert.pem(), other_key.serialize_pem());
    assert!(
        GrpcTlsConfig::from_pem(std::slice::from_ref(&ca_pem), Some(mismatch.as_bytes())).is_err()
    );
    // Multiple private keys.
    let two_keys = format!(
        "{}{}{}",
        leaf_cert.pem(),
        leaf_key.serialize_pem(),
        other_key.serialize_pem()
    );
    assert!(
        GrpcTlsConfig::from_pem(std::slice::from_ref(&ca_pem), Some(two_keys.as_bytes())).is_err()
    );
    // Matching cert + key succeeds and accepts grpcs:// origin with userinfo stripped.
    let valid_id = format!("{}{}", leaf_cert.pem(), leaf_key.serialize_pem());
    let mtls = GrpcTlsConfig::from_pem(&[ca_pem.clone(), ca_pem], Some(valid_id.as_bytes()))
        .expect("valid mTLS config with repeated CA bundle");
    let shared = super::Shared::unconnected_tls(
        "grpcs://user:secret@worker:8443",
        DEFAULT_CONNECT_TIMEOUT,
        None,
        Some(mtls.clone()),
        None,
    )
    .expect("grpcs origin with tls");
    assert_eq!(shared.origin.scheme_str(), Some("https"));
    assert_eq!(
        shared.origin.authority().map(|a| a.as_str()),
        Some("worker:8443")
    );
    let ipv6 = super::Shared::unconnected_tls(
        "grpcs://[::1]:8443",
        DEFAULT_CONNECT_TIMEOUT,
        None,
        Some(mtls),
        None,
    )
    .expect("grpcs IPv6 origin with tls");
    assert_eq!(
        ipv6.origin.authority().map(|a| a.as_str()),
        Some("[::1]:8443")
    );
}

#[test]
fn grpc_tls_config_rejects_mixed_valid_and_malformed_pem_bundles() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};

    use super::GrpcTlsConfig;

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.self_signed(&ca_key).expect("ca cert");
    let ca_pem = ca_cert.pem();
    let issuer = Issuer::new(ca_params, ca_key);
    let leaf_key = KeyPair::generate().expect("leaf key");
    let leaf_cert = CertificateParams::default()
        .signed_by(&leaf_key, &issuer)
        .expect("leaf cert");
    let valid_id = format!("{}{}", leaf_cert.pem(), leaf_key.serialize_pem());

    let begin_cert = concat!("-----BEGIN ", "CERTIFICATE-----");
    let end_cert = concat!("-----END ", "CERTIFICATE-----");
    let cases = [
        (
            "indented begin",
            format!("{ca_pem}  {begin_cert}\nAAAA\n{end_cert}\n"),
        ),
        (
            "indented end",
            format!("{ca_pem}{begin_cert}\nAAAA\n  {end_cert}\n"),
        ),
        (
            "both boundaries indented",
            format!("{ca_pem}  {begin_cert}\n!!!not-base64!!!\n  {end_cert}\n"),
        ),
        (
            "nested begin",
            format!("{ca_pem}{begin_cert}\n{begin_cert}\nAAAA\n{end_cert}\n"),
        ),
        ("unclosed begin", format!("{ca_pem}{begin_cert}\nAAAA\n")),
        (
            "mismatched end",
            format!("{ca_pem}{begin_cert}\nAAAA\n-----END OTHER-----\n"),
        ),
    ];
    for (name, malformed_ca) in &cases {
        assert!(
            GrpcTlsConfig::from_pem(&[malformed_ca.as_bytes().to_vec()], None).is_err(),
            "CA bundle with {name} must be rejected"
        );
    }
    for (name, suffix) in [
        (
            "indented begin",
            format!("  {begin_cert}\nAAAA\n{end_cert}\n"),
        ),
        (
            "both boundaries indented",
            format!("  {begin_cert}\n!!!not-base64!!!\n  {end_cert}\n"),
        ),
        (
            "nested begin",
            format!("{begin_cert}\n{begin_cert}\nAAAA\n{end_cert}\n"),
        ),
        ("unclosed begin", format!("{begin_cert}\nAAAA\n")),
    ] {
        let malformed_id = format!("{valid_id}{suffix}");
        assert!(
            GrpcTlsConfig::from_pem(&[ca_pem.as_bytes().to_vec()], Some(malformed_id.as_bytes()))
                .is_err(),
            "client identity with {name} must be rejected"
        );
    }
}

#[test]
fn grpc_tls_config_validates_client_intermediate_certificates() {
    use rcgen::{BasicConstraints, CertificateParams, CustomExtension, IsCa, Issuer, KeyPair};

    use super::GrpcTlsConfig;

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_pem = ca_params.self_signed(&ca_key).expect("ca cert").pem();
    let root_issuer = Issuer::new(ca_params, ca_key);

    let mut inter_params = CertificateParams::default();
    inter_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    // Critical inhibitAnyPolicy (2.5.29.54 = INTEGER 0) that EndEntityCert rejects.
    let mut inhibit_any =
        CustomExtension::from_oid_content(&[2, 5, 29, 54], vec![0x02, 0x01, 0x00]);
    inhibit_any.set_criticality(true);
    inter_params.custom_extensions.push(inhibit_any);
    let inter_key = KeyPair::generate().expect("inter key");
    let inter_pem = inter_params
        .signed_by(&inter_key, &root_issuer)
        .expect("inter cert")
        .pem();
    let inter_issuer = Issuer::new(inter_params, inter_key);

    let leaf_key = KeyPair::generate().expect("leaf key");
    let leaf_pem = CertificateParams::default()
        .signed_by(&leaf_key, &inter_issuer)
        .expect("leaf cert")
        .pem();
    let leaf_id = format!("{leaf_pem}{}", leaf_key.serialize_pem());

    let valid_chain = format!("{leaf_id}{inter_pem}");
    assert!(
        GrpcTlsConfig::from_pem(&[ca_pem.as_bytes().to_vec()], Some(valid_chain.as_bytes()))
            .is_ok(),
        "valid intermediate CA with critical inhibitAnyPolicy must be accepted"
    );

    let begin_cert = concat!("-----BEGIN ", "CERTIFICATE-----");
    let end_cert = concat!("-----END ", "CERTIFICATE-----");
    for bad_b64 in ["AQIDBA==", "MAIwAA=="] {
        let bad_chain = format!("{leaf_id}\n{begin_cert}\n{bad_b64}\n{end_cert}\n");
        let Err(err) =
            GrpcTlsConfig::from_pem(&[ca_pem.as_bytes().to_vec()], Some(bad_chain.as_bytes()))
        else {
            panic!("malformed intermediate ({bad_b64}) must be rejected");
        };
        assert!(!err.to_string().contains(bad_b64), "{err}");
    }
}

#[tokio::test]
async fn connect_channel_handles_oversized_connect_timeout_without_panicking() {
    let refused = testing::refused_endpoint();
    for timeout in [Duration::MAX, Duration::from_secs(u64::MAX)] {
        let err = super::connect_channel_with_timeout(&refused.url, timeout)
            .await
            .err()
            .expect("refused endpoint fails without panicking on oversized timeout");
        assert!(!err.to_string().is_empty());
    }
}

/// The origin's authority, the `:authority` of every call, is the host and
/// port as the endpoint wrote them (an IPv6 literal's brackets, a port left
/// to the default), never the userinfo in front of them.
#[test]
fn the_origin_authority_is_the_host_and_port_without_the_userinfo() {
    for (endpoint, authority) in [
        ("grpc://user:secret@worker:8080", "worker:8080"),
        // A raw `@` inside the userinfo: the host follows the last one.
        ("grpc://user:p@ss@worker:8080", "worker:8080"),
        ("http://token@10.0.0.5:8000", "10.0.0.5:8000"),
        ("grpc://user:secret@[::1]:8080", "[::1]:8080"),
        ("grpc://user:secret@worker", "worker"),
        ("grpc://worker:8080", "worker:8080"),
        ("http://[::1]:8080", "[::1]:8080"),
        ("http://worker", "worker"),
    ] {
        let channel = Channel::unconnected(endpoint, DEFAULT_CONNECT_TIMEOUT).expect(endpoint);
        assert_eq!(
            channel.shared.origin.authority().map(|a| a.as_str()),
            Some(authority),
            "{endpoint}"
        );
    }
}

#[test]
fn normalize_grpc_to_http() {
    assert_eq!(
        normalize_grpc_endpoint("grpc://worker:8080"),
        "http://worker:8080"
    );
}

#[test]
fn normalize_grpcs_to_https() {
    assert_eq!(
        normalize_grpc_endpoint("grpcs://worker:8443"),
        "https://worker:8443"
    );
}

#[test]
fn normalize_passes_http_through() {
    assert_eq!(
        normalize_grpc_endpoint("http://worker:8080"),
        "http://worker:8080"
    );
}

#[test]
fn normalize_passes_https_through() {
    assert_eq!(
        normalize_grpc_endpoint("https://worker:8443"),
        "https://worker:8443"
    );
}

#[test]
fn normalize_passes_unknown_scheme_through() {
    assert_eq!(
        normalize_grpc_endpoint("tcp://worker:9000"),
        "tcp://worker:9000"
    );
}

#[test]
fn normalize_passes_schemeless_through() {
    assert_eq!(normalize_grpc_endpoint("worker:8080"), "worker:8080");
}

#[test]
fn normalize_handles_path_after_authority() {
    assert_eq!(
        normalize_grpc_endpoint("grpc://worker:8080/some/path"),
        "http://worker:8080/some/path"
    );
}

#[test]
fn normalize_is_case_sensitive_on_scheme() {
    assert_eq!(
        normalize_grpc_endpoint("GRPC://worker:8080"),
        "GRPC://worker:8080"
    );
}

async fn drive_alone<IO>(
    connection: h2::client::Connection<IO, Bytes>,
    pings: h2::PingPong,
    interval: Duration,
    timeout: Duration,
) -> Result<(), BoxError>
where
    IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    drive(connection, pings, interval, timeout, &End::default()).await
}

async fn channel_over<IO>(io: IO, stream_window: u32, connection_window: u32) -> Channel
where
    IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin + 'static,
{
    channel_over_with(
        io,
        stream_window,
        connection_window,
        KEEPALIVE_INTERVAL,
        KEEPALIVE_TIMEOUT,
    )
    .await
}

async fn channel_over_with<IO>(
    io: IO,
    stream_window: u32,
    connection_window: u32,
    interval: Duration,
    timeout: Duration,
) -> Channel
where
    IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Send + Unpin + 'static,
{
    let (requests, mut driver) = open(io, stream_window, connection_window)
        .await
        .expect("h2 handshake");
    let pings = driver.ping_pong().expect("the connection's pings");
    let end = Arc::new(End::default());
    let ended = Arc::clone(&end);
    #[expect(clippy::disallowed_methods, reason = "test-only connection task")]
    tokio::spawn(async move {
        let _ = drive(driver, pings, interval, timeout, &ended).await;
    });
    let channel = Channel::unconnected("http://unused.invalid", DEFAULT_CONNECT_TIMEOUT)
        .expect("a plain origin");
    *channel
        .shared
        .live
        .lock()
        .expect("the test channel's connection lock") = Some(Connection { requests, end });
    channel
}

fn request(path: &str, body: tonic::body::Body) -> http::Request<tonic::body::Body> {
    http::Request::post(path)
        .header("content-type", "application/grpc")
        .header("te", "trailers")
        .body(body)
        .expect("request")
}

async fn call(
    channel: &mut Channel,
    request: http::Request<tonic::body::Body>,
) -> Result<http::Response<RecvBody>, BoxError> {
    poll_fn(|cx| channel.poll_ready(cx)).await?;
    channel.call(request).await
}

struct OneFrame(Option<Bytes>);

impl http_body::Body for OneFrame {
    type Data = Bytes;
    type Error = tonic::Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, tonic::Status>>> {
        Poll::Ready(self.0.take().map(|data| Ok(Frame::data(data))))
    }

    fn is_end_stream(&self) -> bool {
        self.0.is_none()
    }
}

async fn serve_grpc_ok<IO>(io: IO, on_request: impl Fn(&http::Request<h2::RecvStream>))
where
    IO: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let mut connection = h2::server::handshake(io).await.expect("h2 handshake");
    while let Some(Ok((request, mut respond))) = connection.accept().await {
        on_request(&request);
        let response = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .header(super::INSTANCE_ID_METADATA_KEY, "ok-peer")
            .body(())
            .expect("response");
        let mut send = respond
            .send_response(response, false)
            .expect("send headers");
        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
            .expect("send the message");
        let mut trailers = http::HeaderMap::new();
        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
        send.send_trailers(trailers).expect("send trailers");
        // The request's body, unread, outlives the answer: no reset
        // for a body that arrives after the answer went out.
        drop(request);
    }
}

struct OkPeer {
    url: String,
    connections: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    requests: Arc<AtomicUsize>,
    tasks_at_request: Arc<AtomicUsize>,
    authorities: Arc<Mutex<Vec<String>>>,
    serving: tokio::task::JoinHandle<()>,
}

impl OkPeer {
    async fn start(address: &str) -> Self {
        let listener = TcpListener::bind(address).await.expect("a loopback port");
        let url = format!(
            "http://{}",
            listener.local_addr().expect("the bound address")
        );
        let connections = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::new(AtomicUsize::new(0));
        let tasks_at_request = Arc::new(AtomicUsize::new(0));
        let authorities = Arc::new(Mutex::new(Vec::new()));
        let (kept, served, tasks, seen) = (
            Arc::clone(&connections),
            Arc::clone(&requests),
            Arc::clone(&tasks_at_request),
            Arc::clone(&authorities),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only peer, stopped by the test"
        )]
        let serving = tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.expect("accept");
                let (served, tasks, seen) =
                    (Arc::clone(&served), Arc::clone(&tasks), Arc::clone(&seen));
                #[expect(clippy::disallowed_methods, reason = "test-only peer connection")]
                let connection = tokio::spawn(serve_grpc_ok(stream, move |request| {
                    served.fetch_add(1, Ordering::SeqCst);
                    tasks.store(
                        tokio::runtime::Handle::current()
                            .metrics()
                            .num_alive_tasks(),
                        Ordering::SeqCst,
                    );
                    seen.lock().expect("the peer's authorities").push(
                        request
                            .uri()
                            .authority()
                            .map(ToString::to_string)
                            .unwrap_or_default(),
                    );
                }));
                kept.lock()
                    .expect("the peer's connections")
                    .push(connection);
            }
        });
        Self {
            url,
            connections,
            requests,
            tasks_at_request,
            authorities,
            serving,
        }
    }

    fn connections(&self) -> usize {
        self.connections
            .lock()
            .expect("the peer's connections")
            .len()
    }

    fn authorities(&self) -> Vec<String> {
        self.authorities
            .lock()
            .expect("the peer's authorities")
            .clone()
    }

    async fn stop(self) -> String {
        self.serving.abort();
        let _ = self.serving.await;
        let connections =
            std::mem::take(&mut *self.connections.lock().expect("the peer's connections"));
        for connection in connections {
            connection.abort();
            let _ = connection.await;
        }
        self.url
    }
}

#[tokio::test]
async fn a_call_spawns_no_task() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let client = TokenSpeedSchedulerClient::connect(&peer.url)
        .await
        .expect("the peer accepts the dial");
    // One call first, so the peer's connection task exists before the count.
    client.health_check().await.expect("the peer answers OK");
    let metrics = tokio::runtime::Handle::current().metrics();
    let before = metrics.num_alive_tasks();
    for _ in 0..3 {
        client.health_check().await.expect("the peer answers OK");
    }
    assert_eq!(peer.requests.load(Ordering::SeqCst), 4);
    assert_eq!(
        peer.tasks_at_request.load(Ordering::SeqCst),
        before,
        "a task was alive during the call that was not before it"
    );
    assert_eq!(metrics.num_alive_tasks(), before);
    assert_eq!(peer.connections(), 1);
}

#[expect(
    clippy::print_stderr,
    reason = "a host without IPv6 loopback is told why the test ended early"
)]
fn no_ipv6_loopback(error: &io::Error) {
    eprintln!("no IPv6 loopback on this host ({error}); the bracketed dial is not exercised here");
}

#[tokio::test]
async fn a_bracketed_ipv6_origin_dials_the_address_inside_the_brackets() {
    if let Err(error) = TcpListener::bind("[::1]:0").await {
        no_ipv6_loopback(&error);
        return;
    }
    let peer = OkPeer::start("[::1]:0").await;
    assert!(peer.url.starts_with("http://[::1]:"), "{}", peer.url);
    let client = TokenSpeedSchedulerClient::connect(&peer.url)
        .await
        .expect("the peer on the IPv6 loopback accepts the dial");
    client.health_check().await.expect("the peer answers OK");
    assert_eq!(peer.requests.load(Ordering::SeqCst), 1);
    assert_eq!(peer.authorities(), [peer.url.trim_start_matches("http://")]);
    peer.stop().await;
}

#[tokio::test]
async fn the_authority_on_the_wire_is_the_host_and_port_without_the_userinfo() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let host_port = peer.url.trim_start_matches("http://").to_owned();
    let client = TokenSpeedSchedulerClient::connect(&format!("grpc://user:secret@{host_port}"))
        .await
        .expect("the peer accepts the dial");
    client.health_check().await.expect("the peer answers OK");
    let plain = TokenSpeedSchedulerClient::connect(&peer.url)
        .await
        .expect("the peer accepts the dial");
    plain.health_check().await.expect("the peer answers OK");
    assert_eq!(peer.authorities(), [host_port.clone(), host_port]);
    peer.stop().await;
}

async fn header_peer() -> (String, Arc<Mutex<Vec<http::HeaderMap>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the bound address")
    );
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only peer, ended with the test's runtime"
    )]
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept");
            let kept = Arc::clone(&kept);
            #[expect(clippy::disallowed_methods, reason = "test-only peer connection")]
            tokio::spawn(serve_grpc_ok(stream, move |request| {
                kept.lock()
                    .expect("the heard headers")
                    .push(request.headers().clone());
            }));
        }
    });
    (url, heard)
}

#[tokio::test]
async fn a_keyed_channel_sends_the_key_on_every_call_and_a_bare_one_sends_none() {
    let (url, heard) = header_peer().await;
    let dial = EngineDial::default().with_api_key("made-up-key");
    let keyed = TokenSpeedSchedulerClient::connect_with(&url, Arc::new(NoopTraceInjector), &dial)
        .await
        .expect("the peer accepts the dial");
    keyed.health_check().await.expect("the peer answers OK");
    keyed.health_check().await.expect("the peer answers OK");
    let bare = TokenSpeedSchedulerClient::connect(&url)
        .await
        .expect("the peer accepts the dial");
    bare.health_check().await.expect("the peer answers OK");

    let heard = heard.lock().expect("the heard headers").clone();
    let [first, second, plain] = heard.as_slice() else {
        panic!("three requests, heard {}", heard.len());
    };
    for keyed in [first, second] {
        let key = keyed
            .get(http::header::AUTHORIZATION)
            .expect("the key rides the call");
        assert_eq!(key, "Bearer made-up-key");
        let mut less = keyed.clone();
        less.remove(http::header::AUTHORIZATION);
        assert_eq!(&less, plain);
    }
    assert!(
        plain.get(http::header::AUTHORIZATION).is_none(),
        "{plain:?}"
    );
}

#[test]
fn the_key_is_made_once_a_channel_and_marked_sensitive() {
    let channel = |key| {
        let dial = EngineDial::for_key(key);
        Channel::unconnected_with("grpc://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, &dial)
    };
    let keyed = channel(Some("made-up-key")).expect("valid key");
    let made = keyed.shared.authorization.as_ref().expect("key's header");
    assert!(made.is_sensitive());
    assert!(!format!("{made:?}").contains("made-up-key"), "{made:?}");
    for key in [None, Some("")] {
        let bare = channel(key).expect("anonymous");
        assert!(bare.shared.authorization.is_none());
    }
    for key in [
        "made-up-key ",
        "made-up-key\t",
        "made-up\nkey",
        "made-up\u{7f}",
    ] {
        let refused = channel(Some(key)).err().expect("invalid header");
        assert!(!refused.to_string().contains("made-up"));
    }
}

#[tokio::test]
async fn connect_channel_rejects_malformed_key_before_dialing() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_pem = ca_params.self_signed(&ca_key).expect("ca cert").pem();
    let tls = super::GrpcTlsConfig::from_pem(&[ca_pem.into_bytes()], None).expect("tls");

    for bad_key in ["made-up-key ", "made-up\nkey"] {
        let dial = EngineDial::for_key(Some(bad_key));
        let plain =
            super::connect_channel_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
                .await
                .err()
                .expect("connect_channel_with rejects malformed key");
        assert!(!plain.to_string().contains("made-up"), "{plain}");

        let secure = super::connect_channel_with_tls(
            &format!("grpcs://{addr}"),
            DEFAULT_CONNECT_TIMEOUT,
            &dial,
            Some(tls.clone()),
        )
        .await
        .err()
        .expect("connect_channel_with_tls rejects malformed key");
        assert!(!secure.to_string().contains("made-up"), "{secure}");
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(20), listener.accept())
            .await
            .is_err(),
        "malformed key must fail before dialing the peer"
    );
}

#[test]
fn the_header_maker_refuses_a_key_that_is_no_header_value_in_words_without_it() {
    for key in ["made-up-key ", "made-up-key\t", "made-up\nkey"] {
        let Err(refused) = bearer(key) else {
            panic!("a key that is no header value was taken");
        };
        let text = format!("{refused} {refused:?}");
        assert!(!text.contains("made-up"), "{text}");
        assert!(text.contains("API key"), "{text}");
        assert!(!super::is_key_independent_connect_failure(
            &refused.to_string()
        ));
    }
    assert!(super::is_key_independent_connect_failure(
        "no connection to 127.0.0.1:9000 within 10s"
    ));
}

#[tokio::test]
async fn a_request_body_that_fails_ends_the_call_with_its_error() {
    struct Refusing;
    impl http_body::Body for Refusing {
        type Data = Bytes;
        type Error = tonic::Status;
        fn poll_frame(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, tonic::Status>>> {
            Poll::Ready(Some(Err(tonic::Status::resource_exhausted(
                "the message is larger than the limit",
            ))))
        }
    }
    let peer = OkPeer::start("127.0.0.1:0").await;
    let mut channel = Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("a channel");
    poll_fn(|cx| channel.poll_ready(cx))
        .await
        .expect("the channel is ready");
    let request = http::Request::post("/smg.test.Refusing/Call")
        .body(tonic::body::Body::new(Refusing))
        .expect("request");
    let failure = tokio::time::timeout(Duration::from_secs(5), channel.call(request))
        .await
        .expect("the call ends with the body's error, not with a wait for the peer")
        .expect_err("the body refused its message");
    let status = tonic::Status::from_error(failure);
    assert_eq!(status.code(), tonic::Code::ResourceExhausted, "{status:?}");
    assert!(!is_transport_failure(&status), "{status:?}");
    peer.stop().await;
}

#[tokio::test]
async fn a_dead_connection_is_redialled_once_under_the_next_calls() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let client = TokenSpeedSchedulerClient::connect(&peer.url)
        .await
        .expect("the peer accepts the dial");
    client.health_check().await.expect("the peer answers OK");
    let url = peer.stop().await;
    let failure = tokio::time::timeout(Duration::from_secs(10), client.health_check())
        .await
        .expect("the call ends with the connection")
        .expect_err("the connection is gone");
    assert!(
        is_transport_failure(&failure) || failure.code() == tonic::Code::Unavailable,
        "{failure:?}"
    );

    let restarted = OkPeer::start(url.trim_start_matches("http://")).await;
    let calls = (0..8).map(|_| {
        let client = client.clone();
        async move { client.health_check().await }
    });
    for answer in futures::future::join_all(calls).await {
        answer.expect("the restarted peer answers OK");
    }
    assert_eq!(restarted.requests.load(Ordering::SeqCst), 8);
    assert_eq!(
        restarted.connections(),
        1,
        "eight callers on a dead connection dial once"
    );
}

async fn read_frame<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
) -> Option<(u8, u8, u32, Vec<u8>)> {
    let mut header = [0u8; 9];
    reader.read_exact(&mut header).await.ok()?;
    let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
    let id = u32::from_be_bytes([header[5], header[6], header[7], header[8]]) & 0x7fff_ffff;
    let mut payload = vec![0u8; len];
    reader
        .read_exact(&mut payload)
        .await
        .expect("a frame payload");
    Some((header[3], header[4], id, payload))
}

async fn write_frame<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    kind: u8,
    flags: u8,
    stream_id: u32,
    payload: &[u8],
) {
    let mut frame = Vec::with_capacity(9 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
    frame.push(kind);
    frame.push(flags);
    frame.extend_from_slice(&stream_id.to_be_bytes());
    frame.extend_from_slice(payload);
    let _ = writer.write_all(&frame).await;
    let _ = writer.flush().await;
}

#[tokio::test]
async fn a_one_message_request_is_one_data_frame_that_ends_the_stream() {
    const DATA: u8 = 0x0;
    const HEADERS: u8 = 0x1;
    const END_STREAM: u8 = 0x1;
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the bound address")
    );
    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let peer = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut preface = [0u8; 24];
        stream.read_exact(&mut preface).await.expect("the preface");
        stream
            .write_all(&[0, 0, 0, 0x4, 0, 0, 0, 0, 0])
            .await
            .expect("the server preface");
        let mut frames = Vec::new();
        loop {
            let (kind, flags, id, payload) = read_frame(&mut stream).await.expect("a frame");
            if id == 0 {
                continue; // SETTINGS, their ACK, WINDOW_UPDATE
            }
            frames.push((kind, flags, payload.len()));
            if flags & END_STREAM != 0 {
                return frames;
            }
        }
    });
    let client = TokenSpeedSchedulerClient::connect(&url)
        .await
        .expect("the peer accepts the dial");
    let call = tokio::time::timeout(Duration::from_millis(500), client.health_check());
    let frames = tokio::select! {
        frames = peer => frames.expect("peer task"),
        _ = call => panic!("the peer answers nothing"),
    };
    assert_eq!(frames.len(), 2, "{frames:?}");
    assert_eq!(frames[0].0, HEADERS, "{frames:?}");
    assert_eq!(frames[0].1 & END_STREAM, 0, "{frames:?}");
    assert_eq!(frames[1].0, DATA, "{frames:?}");
    assert_eq!(frames[1].1 & END_STREAM, END_STREAM, "{frames:?}");
    assert_eq!(
        frames[1].2, 5,
        "a gRPC frame of an empty message: {frames:?}"
    );
}

struct WriteEnds {
    io: DuplexStream,
    written: usize,
    ends: Arc<Mutex<Vec<usize>>>,
}

impl tokio::io::AsyncRead for WriteEnds {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for WriteEnds {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.poll_write_vectored(cx, &[io::IoSlice::new(buf)])
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let whole: Vec<u8> = bufs.iter().flat_map(|buf| buf.iter().copied()).collect();
        let this = &mut *self;
        let written = std::task::ready!(Pin::new(&mut this.io).poll_write(cx, &whole))?;
        this.written += written;
        this.ends.lock().expect("the write ends").push(this.written);
        Poll::Ready(Ok(written))
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

/// h2 gives a stream no send capacity before it has written the stream's HEADERS, so a body write
/// that waited for capacity let the connection write the HEADERS alone and the DATA in a second
/// write.
#[tokio::test]
async fn a_one_message_request_leaves_in_one_write() {
    const HEADERS: u8 = 0x1;
    const END_STREAM: u8 = 0x1;
    let (client_io, mut server_io) = tokio::io::duplex(64 * 1024);
    let ends = Arc::new(Mutex::new(Vec::new()));
    let io = WriteEnds {
        io: client_io,
        written: 0,
        ends: Arc::clone(&ends),
    };
    let mut channel = channel_over(io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let peer = tokio::spawn(async move {
        let mut preface = [0u8; 24];
        server_io
            .read_exact(&mut preface)
            .await
            .expect("the preface");
        write_frame(&mut server_io, 0x4, 0, 0, &[]).await;
        let mut read = preface.len();
        let mut headers_at = None;
        loop {
            let (kind, flags, id, payload) = read_frame(&mut server_io).await.expect("a frame");
            let at = read;
            read += 9 + payload.len();
            if id != 0 && kind == HEADERS {
                headers_at = Some(at);
            }
            if id != 0 && flags & END_STREAM != 0 {
                // The pipe goes back open: its close would end the call.
                return (
                    headers_at.expect("the HEADERS ahead of the end"),
                    read,
                    server_io,
                );
            }
        }
    });
    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from(vec![1u8; 1024]))));
    let answer = tokio::time::timeout(
        Duration::from_millis(500),
        call(&mut channel, request("/a.B/C", body)),
    );
    let (headers_at, end, _server_io) = tokio::select! {
        sent = peer => sent.expect("peer task"),
        _ = answer => panic!("the peer answers nothing"),
    };
    let ends = ends.lock().expect("the write ends").clone();
    assert!(
        !ends.iter().any(|&at| headers_at < at && at < end),
        "a write ended inside the request ({headers_at}..{end}): {ends:?}"
    );
}

#[tokio::test]
async fn a_peer_that_answers_before_reading_the_request_is_heard() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer")]
    tokio::spawn(async move {
        let mut connection = h2::server::handshake(server_io)
            .await
            .expect("h2 handshake");
        while let Some(Ok((_request, mut respond))) = connection.accept().await {
            let response = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .header("grpc-status", "8")
                .body(())
                .expect("response");
            respond
                .send_response(response, true)
                .expect("the trailers-only answer");
        }
    });
    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    // Four times the peer's default stream window: the write stalls.
    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from(vec![0u8; 256 * 1024]))));
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        call(&mut channel, request("/smg.test.Early/Unary", body)),
    )
    .await
    .expect("the answer arrives while the write waits")
    .expect("the peer's answer, not the write's end");
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.headers().get("grpc-status").map(|v| v.as_bytes()),
        Some(&b"8"[..])
    );
}

#[tokio::test]
async fn the_channel_advertises_its_stream_window_and_header_table() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");

    let read_settings = async {
        let (mut sock, _) = listener.accept().await?;
        let mut preface = [0u8; 24];
        sock.read_exact(&mut preface).await?;
        assert_eq!(&preface[..16], b"PRI * HTTP/2.0\r\n");
        let (kind, _flags, _id, payload) = read_frame(&mut sock).await.expect("a frame");
        assert_eq!(kind, 0x4, "first frame must be SETTINGS");
        Ok::<_, BoxError>(payload)
    };
    let url = format!("http://{addr}");
    let (payload, _connected) =
        tokio::try_join!(read_settings, super::connect_channel(&url)).expect("connect");

    let (entries, _) = payload.as_chunks::<6>();
    let advertised = |id: u16| {
        entries
            .iter()
            .find(|e| u16::from_be_bytes([e[0], e[1]]) == id)
            .map(|e| u32::from_be_bytes([e[2], e[3], e[4], e[5]]))
    };
    assert_eq!(advertised(0x4), Some(STREAM_WINDOW));
    assert_eq!(advertised(0x1), Some(1024));
}

#[derive(Debug)]
enum BlastOutcome {
    ClientGoAway(h2::Reason),
    StillOpen,
}

async fn blast_unread_data_frames(
    stream_window: u32,
    connection_window: u32,
    frames: usize,
) -> BlastOutcome {
    // Keep the HTTP/2 exchange in memory: closing TCP with unread DATA can surface as a connection
    // reset on macOS instead of the GOAWAY.
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);

    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer, joined below")]
    let server = tokio::spawn(async move {
        let mut conn = h2::server::handshake(server_io)
            .await
            .expect("h2 handshake");
        let (_request, mut respond) = conn
            .accept()
            .await
            .expect("client opened a stream")
            .expect("valid request");
        let response = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("response");
        let mut send = respond
            .send_response(response, false)
            .expect("send headers");
        send.reserve_capacity(frames);
        for sent in 0..frames {
            // Every frame must be queued; a short blast would let `StillOpen` below pass vacuously.
            send.send_data(Bytes::from_static(b"x"), false)
                .unwrap_or_else(|err| panic!("send_data failed after {sent} frames: {err}"));
        }
        match tokio::time::timeout(Duration::from_secs(5), conn.accept()).await {
            Ok(Some(Err(err))) if err.is_go_away() && err.is_remote() => {
                BlastOutcome::ClientGoAway(err.reason().expect("go_away reason"))
            }
            Ok(Some(Err(err))) => panic!("unexpected h2 error: {err}"),
            Ok(Some(Ok(_))) => panic!("client opened a second stream"),
            Ok(None) => panic!("client closed mid-blast"),
            Err(_elapsed) => BlastOutcome::StillOpen,
        }
    });

    let mut channel = channel_over(client_io, stream_window, connection_window).await;
    let response = call(
        &mut channel,
        request("/smg.test.Blast/Stream", tonic::body::Body::empty()),
    )
    .await
    .expect("response headers");
    let _unread_body = response.into_body();

    server.await.expect("server task")
}

#[tokio::test]
async fn oversized_stream_window_goaways_on_unread_token_frames() {
    const MIB: u32 = 1024 * 1024;
    let outcome = blast_unread_data_frames(16 * MIB, 32 * MIB, 70_000).await;
    assert!(
        matches!(
            outcome,
            BlastOutcome::ClientGoAway(h2::Reason::ENHANCE_YOUR_CALM)
        ),
        "expected GOAWAY ENHANCE_YOUR_CALM, got {outcome:?}"
    );
}

#[tokio::test]
async fn the_profile_survives_unread_token_frames() {
    let outcome = blast_unread_data_frames(
        STREAM_WINDOW,
        CONNECTION_WINDOW,
        STREAM_WINDOW as usize + 1_024,
    )
    .await;
    assert!(
        matches!(outcome, BlastOutcome::StillOpen),
        "expected the connection to survive, got {outcome:?}"
    );
}

/// Serve `io` at the frame level: the server preface, SETTINGS and
/// PING acknowledged (pings only when `answer_pings`), a count of the
/// pings received, everything else ignored. Ends when the client closes.
async fn serve_frames(io: DuplexStream, answer_pings: bool, pings: Arc<AtomicUsize>) {
    let (mut reader, mut writer) = tokio::io::split(io);
    let mut preface = [0u8; 24];
    reader
        .read_exact(&mut preface)
        .await
        .expect("client preface");
    writer
        .write_all(&[0, 0, 0, 0x4, 0, 0, 0, 0, 0])
        .await
        .expect("the server's SETTINGS");
    while let Some((kind, flags, _id, payload)) = read_frame(&mut reader).await {
        let ack = match kind {
            0x4 if flags & 0x1 == 0 => Some(vec![0, 0, 0, 0x4, 0x1, 0, 0, 0, 0]),
            0x6 if flags & 0x1 == 0 => {
                pings.fetch_add(1, Ordering::SeqCst);
                answer_pings.then(|| {
                    let mut frame = vec![0, 0, 8, 0x6, 0x1, 0, 0, 0, 0];
                    frame.extend_from_slice(&payload);
                    frame
                })
            }
            _ => None,
        };
        if let Some(frame) = ack {
            let _ = writer.write_all(&frame).await;
        }
    }
}

#[tokio::test]
async fn a_silent_peer_is_dropped_at_the_keep_alive_timeout() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let pings = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    tokio::spawn(serve_frames(server_io, false, Arc::clone(&pings)));
    let (mut connection, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
        .await
        .expect("h2 handshake");
    let ping_pong = driver.ping_pong().expect("the connection's pings");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only connection task, joined below"
    )]
    let driven = tokio::spawn(drive_alone(
        driver,
        ping_pong,
        Duration::from_millis(50),
        Duration::from_millis(50),
    ));
    poll_fn(|cx| connection.poll_ready(cx))
        .await
        .expect("the connection takes a stream");
    let (response, _stream) = connection
        .send_request(
            http::Request::post("http://unused.invalid/smg.test.Silent/Call")
                .body(())
                .expect("request"),
            true,
        )
        .expect("the stream opens");

    let ended = tokio::time::timeout(Duration::from_secs(5), driven)
        .await
        .expect("the connection ends at the keep-alive timeout")
        .expect("connection task");
    assert!(
        ended.is_err(),
        "the keep-alive timeout is the connection's end"
    );
    assert!(pings.load(Ordering::SeqCst) >= 1, "a ping was sent");
    let failure = tokio::time::timeout(Duration::from_secs(5), response)
        .await
        .expect("the call ends with the connection")
        .expect_err("the connection is gone");
    assert!(
        is_transport_failure(&tonic::Status::from_error(Box::new(failure))),
        "the call in flight fails with a transport failure"
    );
}

/// A peer that answers its pings keeps its connection: the pings go out
/// on the interval, idle or not.
#[tokio::test]
async fn pings_go_out_on_the_interval_while_the_peer_answers_them() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let pings = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    tokio::spawn(serve_frames(server_io, true, Arc::clone(&pings)));
    let (_connection, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
        .await
        .expect("h2 handshake");
    let ping_pong = driver.ping_pong().expect("the connection's pings");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only connection task, aborted below"
    )]
    let driven = tokio::spawn(drive_alone(
        driver,
        ping_pong,
        Duration::from_millis(20),
        Duration::from_millis(500),
    ));
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(
        !driven.is_finished(),
        "the connection outlives many intervals"
    );
    assert!(
        pings.load(Ordering::SeqCst) >= 3,
        "pings on the interval: {}",
        pings.load(Ordering::SeqCst)
    );
    driven.abort();
}

#[derive(Default)]
struct Woken(AtomicBool);

impl std::task::Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test(start_paused = true)]
async fn a_connection_under_frames_asks_its_clock_once_an_interval() {
    const FRAMES: u64 = 64;
    CLOCK_POLLS.with(|polls| polls.set(0));
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    let peer = tokio::spawn(async move {
        let (mut reader, mut writer) = tokio::io::split(server_io);
        let mut preface = [0u8; 24];
        reader
            .read_exact(&mut preface)
            .await
            .expect("client preface");
        write_frame(&mut writer, 0x4, 0, 0, &[]).await;
        for n in 0..FRAMES {
            write_frame(&mut writer, 0x6, 0, 0, &n.to_be_bytes()).await;
            loop {
                let (kind, flags, _id, payload) =
                    read_frame(&mut reader).await.expect("the client answers");
                match kind {
                    0x4 if flags & 0x1 == 0 => write_frame(&mut writer, 0x4, 0x1, 0, &[]).await,
                    0x6 if flags & 0x1 == 0x1 && payload == n.to_be_bytes() => break,
                    _ => {}
                }
            }
        }
    });
    let (_connection, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
        .await
        .expect("h2 handshake");
    let ping_pong = driver.ping_pong().expect("the connection's pings");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only connection task, aborted below"
    )]
    let driven = tokio::spawn(drive_alone(
        driver,
        ping_pong,
        KEEPALIVE_INTERVAL,
        KEEPALIVE_TIMEOUT,
    ));
    tokio::time::timeout(Duration::from_secs(5), peer)
        .await
        .expect("every ping is answered")
        .expect("the peer");
    assert_eq!(
        CLOCK_POLLS.with(std::cell::Cell::get),
        1,
        "the clock is asked once an interval, not once a frame"
    );
    driven.abort();
}

#[tokio::test(start_paused = true)]
async fn a_connection_polled_under_another_waker_arms_its_clock_there() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let pings = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    tokio::spawn(serve_frames(server_io, true, Arc::clone(&pings)));
    let (_connection, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
        .await
        .expect("h2 handshake");
    let ping_pong = driver.ping_pong().expect("the connection's pings");
    let mut driven = std::pin::pin!(drive_alone(
        driver,
        ping_pong,
        Duration::from_millis(200),
        Duration::from_secs(5),
    ));
    let (first, second) = (Arc::new(Woken::default()), Arc::new(Woken::default()));
    let first_waker = std::task::Waker::from(Arc::clone(&first));
    let second_waker = std::task::Waker::from(Arc::clone(&second));
    for _ in 0..32 {
        assert!(driven
            .as_mut()
            .poll(&mut Context::from_waker(&first_waker))
            .is_pending());
        tokio::task::yield_now().await;
    }
    assert!(driven
        .as_mut()
        .poll(&mut Context::from_waker(&second_waker))
        .is_pending());
    tokio::task::yield_now().await;
    assert!(
        !second.0.load(Ordering::SeqCst),
        "the connection is quiet before the interval ends"
    );
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(
        second.0.load(Ordering::SeqCst),
        "the clock wakes the waker of the last poll"
    );
}

#[tokio::test(start_paused = true)]
async fn a_clock_turned_away_on_a_spent_budget_is_asked_again() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let pings = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    tokio::spawn(serve_frames(server_io, true, Arc::clone(&pings)));
    let (_connection, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
        .await
        .expect("h2 handshake");
    let ping_pong = driver.ping_pong().expect("the connection's pings");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only connection task, aborted below"
    )]
    let driven = tokio::spawn(async move {
        let mut driven = std::pin::pin!(drive_alone(
            driver,
            ping_pong,
            Duration::from_millis(20),
            Duration::from_millis(500),
        ));
        poll_fn(|cx| {
            while has_budget_remaining() {
                let _ = std::pin::pin!(consume_budget()).poll(cx);
            }
            assert!(driven.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        driven.await
    });
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(!driven.is_finished(), "the connection lives");
    assert!(
        pings.load(Ordering::SeqCst) >= 3,
        "pings on the interval: {}",
        pings.load(Ordering::SeqCst)
    );
    driven.abort();
}

#[derive(Default)]
struct AsksInsideItsWake {
    question: std::sync::OnceLock<Box<dyn Fn() -> bool + Send + Sync>>,
    asked: AtomicUsize,
    told_yes: AtomicUsize,
}

impl std::task::Wake for AsksInsideItsWake {
    fn wake(self: Arc<Self>) {
        if let Some(question) = self.question.get() {
            self.asked.fetch_add(1, Ordering::SeqCst);
            if question() {
                self.told_yes.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

#[test]
fn a_clock_waker_notes_its_wake_before_it_wakes_the_task() {
    let task = Arc::new(AsksInsideItsWake::default());
    let (clock, question) = spent_clock_waker(std::task::Waker::from(Arc::clone(&task)));
    assert!(!question(), "the first ask of the clock waker is spent");
    assert!(task.question.set(Box::new(question)).is_ok());

    clock.wake_by_ref();

    assert_eq!(
        task.asked.load(Ordering::SeqCst),
        1,
        "the task is woken once"
    );
    assert_eq!(
        task.told_yes.load(Ordering::SeqCst),
        1,
        "the wake is noted before the task is woken"
    );
}

#[test]
fn a_status_made_of_an_http2_fault_is_a_transport_failure() {
    for (reason, code) in [
        (
            h2::Reason::ENHANCE_YOUR_CALM,
            tonic::Code::ResourceExhausted,
        ),
        (h2::Reason::PROTOCOL_ERROR, tonic::Code::Internal),
        (h2::Reason::REFUSED_STREAM, tonic::Code::Unavailable),
        (h2::Reason::CANCEL, tonic::Code::Cancelled),
    ] {
        let status = tonic::Status::from_error(Box::new(h2::Error::from(reason)));
        assert_eq!(status.code(), code, "tonic's own code for {reason:?}");
        assert!(is_transport_failure(&status), "{reason:?}");
    }
    assert!(!is_transport_failure(&tonic::Status::resource_exhausted(
        "busy"
    )));
    assert!(!is_transport_failure(&tonic::Status::internal("boom")));
    let other = tonic::Status::from_error(Box::new(io::Error::other("not http/2")));
    assert_eq!(other.code(), tonic::Code::Unknown);
    assert!(!is_transport_failure(&other));
}

#[derive(Clone, Copy, Debug)]
enum SocketEnd {
    Reset,
    Close,
}

/// Reads all of the request, so a plain close afterwards is a FIN, not a reset over unread data.
async fn read_the_request(stream: &mut TcpStream) {
    const DATA: u8 = 0x0;
    const HEADERS: u8 = 0x1;
    const END_STREAM: u8 = 0x1;
    let mut preface = [0u8; 24];
    stream.read_exact(&mut preface).await.expect("the preface");
    loop {
        let (kind, flags, _id, _payload) = read_frame(stream).await.expect("a frame");
        if matches!(kind, DATA | HEADERS) && flags & END_STREAM != 0 {
            return;
        }
    }
}

async fn a_peer_that_ends_the_socket(end: SocketEnd) -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port of the system's choice");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the bound address")
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only peer; it ends with the test's runtime"
    )]
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.expect("accept");
            stream
                .write_all(&[0, 0, 0, 0x4, 0, 0, 0, 0, 0])
                .await
                .expect("the server preface");
            read_the_request(&mut stream).await;
            if let SocketEnd::Reset = end {
                stream.set_zero_linger().expect("a zero linger");
            }
            drop(stream);
        }
    });
    url
}

fn io_error_kind_in(status: &tonic::Status) -> Option<io::ErrorKind> {
    let mut source = std::error::Error::source(status);
    while let Some(error) = source {
        if let Some(io) = error.downcast_ref::<io::Error>() {
            return Some(io.kind());
        }
        if let Some(io) = error
            .downcast_ref::<h2::Error>()
            .and_then(h2::Error::get_io)
        {
            return Some(io.kind());
        }
        source = error.source();
    }
    None
}

#[tokio::test]
async fn a_status_made_of_the_socket_failing_under_the_call_is_a_transport_failure() {
    for end in [SocketEnd::Reset, SocketEnd::Close] {
        let url = a_peer_that_ends_the_socket(end).await;
        let client = TokenSpeedSchedulerClient::connect(&url)
            .await
            .expect("the peer accepts the dial");
        let status = tokio::time::timeout(Duration::from_secs(10), client.health_check())
            .await
            .expect("the call ends with the socket")
            .expect_err("the peer answers no call");
        assert_eq!(status.code(), tonic::Code::Unknown, "{end:?}: {status:?}");
        assert!(
            status.message().starts_with("transport error"),
            "{end:?}: {status:?}"
        );
        assert!(
            matches!(
                io_error_kind_in(&status),
                Some(io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe)
            ),
            "{end:?}: {status:?}"
        );
        assert!(is_transport_failure(&status), "{end:?}: {status:?}");
    }

    let (_, status) = a_refused_dial().await;
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::ConnectionRefused),
        "{status:?}"
    );
    assert!(!is_transport_failure(&status), "{status:?}");
}

async fn a_refused_dial() -> (String, tonic::Status) {
    let refused = testing::refused_endpoint();
    let peer = refused.url.trim_start_matches("grpc://").to_owned();
    let channel = Channel::unconnected(&refused.url, DEFAULT_CONNECT_TIMEOUT).expect("a channel");
    let mut client =
        tokenspeed_proto::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
    let status = client
        .health_check(tonic::Request::new(tokenspeed_proto::HealthCheckRequest {}))
        .await
        .expect_err("nothing listens");
    (peer, status)
}

#[tokio::test]
async fn a_refused_dial_names_the_peer_in_its_error() {
    let (peer, status) = a_refused_dial().await;
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(
        status.message().contains(&peer),
        "the refusal does not name the peer {peer}: {status:?}"
    );
}

#[tokio::test]
async fn a_refused_dial_reads_without_the_peer_for_a_client() {
    let (peer, status) = a_refused_dial().await;
    let without_peer = dial_failure_without_peer(&status).expect("a dial's failure");
    assert!(
        status
            .message()
            .ends_with(&format!("{peer}: {without_peer}")),
        "the message less the peer is not {without_peer}: {status:?}"
    );
    let port = peer.rsplit(':').next().expect("the peer's port");
    assert!(
        !without_peer.contains("127.0.0.1") && !without_peer.contains(port),
        "the peer is left in: {without_peer}"
    );
}

#[test]
fn a_status_that_is_no_failed_dial_has_no_form_without_a_peer() {
    for status in [
        tonic::Status::unavailable("the engine is draining"),
        tonic::Status::internal("the engine failed the request"),
    ] {
        assert_eq!(dial_failure_without_peer(&status), None, "{status:?}");
    }
}

async fn a_peer_that_resets_the_handshake() -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port of the system's choice");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the bound address")
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only peer; it ends with the test's runtime"
    )]
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut preface = [0u8; 24];
            stream
                .read_exact(&mut preface)
                .await
                .expect("the client's connection preface");
            stream.set_zero_linger().expect("a zero linger");
            drop(stream);
        }
    });
    url
}

#[tokio::test]
async fn a_dial_the_peer_resets_during_the_handshake_is_a_transport_failure() {
    let url = a_peer_that_resets_the_handshake().await;
    let channel = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("a channel");
    let mut client =
        tokenspeed_proto::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
    let status = tokio::time::timeout(
        Duration::from_secs(10),
        client.health_check(tonic::Request::new(tokenspeed_proto::HealthCheckRequest {})),
    )
    .await
    .expect("the dial ends with the reset")
    .expect_err("the peer answers no handshake");
    assert_eq!(status.code(), tonic::Code::Unknown, "{status:?}");
    assert!(
        status.message().starts_with("transport error"),
        "{status:?}"
    );
    assert!(
        matches!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe)
        ),
        "{status:?}"
    );
    assert!(is_transport_failure(&status), "{status:?}");
}

async fn serve_late_frames(io: DuplexStream, late: Duration) -> (u32, Vec<u8>) {
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _, WriteHalf},
        sync::Mutex,
    };

    async fn write_frame(
        writer: &Mutex<WriteHalf<DuplexStream>>,
        kind: u8,
        flags: u8,
        stream_id: u32,
        payload: &[u8],
    ) {
        let mut frame = Vec::with_capacity(9 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
        frame.push(kind);
        frame.push(flags);
        frame.extend_from_slice(&stream_id.to_be_bytes());
        frame.extend_from_slice(payload);
        let mut writer = writer.lock().await;
        // The client closes its side after its GOAWAY: late writes may fail.
        let _ = writer.write_all(&frame).await;
        let _ = writer.flush().await;
    }

    let (mut reader, writer) = tokio::io::split(io);
    let writer = Arc::new(Mutex::new(writer));
    let mut preface = [0u8; 24];
    reader
        .read_exact(&mut preface)
        .await
        .expect("client preface");
    assert_eq!(&preface[..16], b"PRI * HTTP/2.0\r\n");
    write_frame(&writer, 0x4, 0, 0, &[]).await; // the server's SETTINGS
    loop {
        let mut header = [0u8; 9];
        reader
            .read_exact(&mut header)
            .await
            .expect("a frame header (the client left without a GOAWAY)");
        let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
        let (kind, flags) = (header[3], header[4]);
        let stream_id =
            u32::from_be_bytes([header[5], header[6], header[7], header[8]]) & 0x7fff_ffff;
        let mut payload = vec![0u8; len];
        reader
            .read_exact(&mut payload)
            .await
            .expect("a frame payload");
        match kind {
            0x4 if flags & 0x1 == 0 => write_frame(&writer, 0x4, 0x1, 0, &[]).await,
            0x6 if flags & 0x1 == 0 => write_frame(&writer, 0x6, 0x1, 0, &payload).await,
            0x1 => {
                write_frame(&writer, 0x1, 0x4, stream_id, &[0x88]).await;
                let writer = Arc::clone(&writer);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test-only h2 peer; the task ends with its one frame"
                )]
                tokio::spawn(async move {
                    tokio::time::sleep(late).await;
                    write_frame(&writer, 0x0, 0, stream_id, b"x").await;
                });
            }
            0x7 => {
                let code = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                return (code, payload[8..].to_vec());
            }
            _ => {}
        }
    }
}

#[tokio::test]
async fn late_frames_on_forgotten_streams_end_the_connection_with_a_transport_failure() {
    // Past h2's limit of 1024 local resets per connection.
    const ABANDONED: usize = 1_100;
    // Past the one second h2 remembers a reset stream for.
    const LATE: Duration = Duration::from_millis(1_500);

    let (client_io, server_io) = tokio::io::duplex(256 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer, joined below")]
    let server = tokio::spawn(serve_late_frames(server_io, LATE));

    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let late = || request("/smg.test.Late/Stream", tonic::body::Body::empty());
    let mut probe = call(&mut channel, late())
        .await
        .expect("probe headers")
        .into_body();
    for _ in 0..ABANDONED {
        let response = call(&mut channel, late()).await.expect("response headers");
        drop(response);
    }

    let (code, debug) = tokio::time::timeout(Duration::from_secs(20), server)
        .await
        .expect("the client went away within the deadline")
        .expect("server task");
    assert_eq!(h2::Reason::from(code), h2::Reason::ENHANCE_YOUR_CALM);
    assert_eq!(debug, b"too_many_internal_resets");

    let failure = loop {
        match poll_fn(|cx| Pin::new(&mut probe).poll_frame(cx)).await {
            Some(Ok(_frame)) => continue,
            Some(Err(failure)) => break failure,
            None => panic!("the probe ended cleanly, not with the connection"),
        }
    };
    let status = tonic::Status::from_error(failure);
    assert!(is_transport_failure(&status), "{status:?}");
    assert_eq!(status.code(), tonic::Code::ResourceExhausted, "{status:?}");
}

async fn serve_reading(
    io: DuplexStream,
    window: u32,
    answer_first: bool,
    received: Arc<AtomicUsize>,
) {
    let mut connection = h2::server::Builder::new()
        .initial_window_size(window)
        .handshake::<_, Bytes>(io)
        .await
        .expect("h2 handshake");
    while let Some(Ok((request, mut respond))) = connection.accept().await {
        let received = Arc::clone(&received);
        #[expect(clippy::disallowed_methods, reason = "test-only h2 peer stream")]
        tokio::spawn(async move {
            let response = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("response");
            let mut answer = answer_first.then(|| {
                respond
                    .send_response(response.clone(), false)
                    .expect("the early head")
            });
            let mut body = request.into_body();
            while let Some(chunk) = body.data().await {
                let chunk = chunk.expect("the request's data");
                body.flow_control()
                    .release_capacity(chunk.len())
                    .expect("release the window");
                received.fetch_add(chunk.len(), Ordering::SeqCst);
            }
            let mut send = match answer.take() {
                Some(send) => send,
                None => respond
                    .send_response(response, false)
                    .expect("the head after the read"),
            };
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
            send.send_trailers(trailers).expect("send trailers");
        });
    }
}

async fn read_to_end(mut body: RecvBody) -> (usize, Option<http::HeaderMap>) {
    let mut bytes = 0;
    let mut trailers = None;
    while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        match frame.expect("a frame of the response").into_data() {
            Ok(data) => bytes += data.len(),
            Err(frame) => trailers = frame.into_trailers().ok(),
        }
    }
    (bytes, trailers)
}

#[tokio::test]
async fn a_request_larger_than_the_peers_window_is_written_in_full() {
    let window = 16 * 1024;
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let received = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer")]
    tokio::spawn(serve_reading(
        server_io,
        window,
        false,
        Arc::clone(&received),
    ));
    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let size = 4 * window as usize;
    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from(vec![3u8; size]))));
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        call(&mut channel, request("/smg.test.Large/Request", body)),
    )
    .await
    .expect("the write completes under the window")
    .expect("the peer answers");
    assert_eq!(response.status(), 200);
    let (_, trailers) = read_to_end(response.into_body()).await;
    assert_eq!(
        trailers.and_then(|t| t.get("grpc-status").cloned()),
        Some(http::HeaderValue::from_static("0"))
    );
    assert_eq!(received.load(Ordering::SeqCst), size);
}

#[tokio::test]
async fn a_peer_that_answers_first_and_then_reads_the_request_receives_all_of_it() {
    let window = 16 * 1024;
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let received = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer")]
    tokio::spawn(serve_reading(
        server_io,
        window,
        true,
        Arc::clone(&received),
    ));
    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let size = 4 * window as usize;
    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from(vec![5u8; size]))));
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        call(&mut channel, request("/smg.test.Early/Read", body)),
    )
    .await
    .expect("the head arrives before the request is read")
    .expect("the peer's head");
    assert_eq!(response.status(), 200);
    assert!(
        received.load(Ordering::SeqCst) < size,
        "the head came first"
    );
    let (_, trailers) =
        tokio::time::timeout(Duration::from_secs(10), read_to_end(response.into_body()))
            .await
            .expect("the rest of the request goes out as the response is read");
    assert_eq!(
        trailers.and_then(|t| t.get("grpc-status").cloned()),
        Some(http::HeaderValue::from_static("0"))
    );
    assert_eq!(received.load(Ordering::SeqCst), size);
}

#[tokio::test]
async fn a_response_larger_than_the_stream_window_is_read_to_the_end() {
    let size = 4 * STREAM_WINDOW as usize;
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer")]
    tokio::spawn(async move {
        let mut connection = h2::server::handshake(server_io)
            .await
            .expect("h2 handshake");
        while let Some(Ok((_request, mut respond))) = connection.accept().await {
            #[expect(clippy::disallowed_methods, reason = "test-only h2 peer stream")]
            tokio::spawn(async move {
                let response = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .body(())
                    .expect("response");
                let mut send = respond
                    .send_response(response, false)
                    .expect("send headers");
                let mut remaining = size;
                while remaining > 0 {
                    send.reserve_capacity(remaining.min(64 * 1024));
                    let granted = poll_fn(|cx| send.poll_capacity(cx))
                        .await
                        .expect("the stream is open")
                        .expect("capacity");
                    let piece = granted.min(remaining);
                    send.send_data(Bytes::from(vec![9u8; piece]), false)
                        .expect("send data");
                    remaining -= piece;
                }
                let mut trailers = http::HeaderMap::new();
                trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                send.send_trailers(trailers).expect("send trailers");
            });
        }
    });
    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let response = call(
        &mut channel,
        request("/smg.test.Large/Response", tonic::body::Body::empty()),
    )
    .await
    .expect("the peer answers");
    let (bytes, trailers) =
        tokio::time::timeout(Duration::from_secs(10), read_to_end(response.into_body()))
            .await
            .expect("the body streams past the window");
    assert_eq!(bytes, size);
    assert_eq!(
        trailers.and_then(|t| t.get("grpc-status").cloned()),
        Some(http::HeaderValue::from_static("0"))
    );
}

async fn serve_goaway_on_the_second_stream(listener: TcpListener, connections: Arc<AtomicUsize>) {
    let mut first_connection = true;
    loop {
        let (socket, _) = listener.accept().await.expect("accept");
        connections.fetch_add(1, Ordering::SeqCst);
        let goaway_on_second = std::mem::take(&mut first_connection);
        #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
        tokio::spawn(async move {
            let (mut reader, mut writer) = tokio::io::split(socket);
            let mut preface = [0u8; 24];
            reader
                .read_exact(&mut preface)
                .await
                .expect("client preface");
            write_frame(&mut writer, 0x4, 0, 0, &[]).await;
            let mut opened: Vec<u32> = Vec::new();
            while let Some((kind, flags, id, payload)) = read_frame(&mut reader).await {
                match kind {
                    0x4 if flags & 0x1 == 0 => write_frame(&mut writer, 0x4, 0x1, 0, &[]).await,
                    0x6 if flags & 0x1 == 0 => {
                        write_frame(&mut writer, 0x6, 0x1, 0, &payload).await;
                    }
                    0x1 => {
                        opened.push(id);
                        if goaway_on_second && opened.len() == 1 {
                            continue;
                        }
                        if goaway_on_second && opened.len() == 2 {
                            let mut goaway = opened[0].to_be_bytes().to_vec();
                            goaway.extend_from_slice(&0u32.to_be_bytes()); // NO_ERROR
                            write_frame(&mut writer, 0x7, 0, 0, &goaway).await;
                            write_frame(&mut writer, 0x1, 0x5, opened[0], &trailers_only_ok())
                                .await;
                            continue;
                        }
                        write_frame(&mut writer, 0x1, 0x5, id, &trailers_only_ok()).await;
                    }
                    _ => {}
                }
            }
        });
    }
}

fn trailers_only_ok() -> Vec<u8> {
    let mut block = vec![0x88, 0x00];
    block.push(b"grpc-status".len() as u8);
    block.extend_from_slice(b"grpc-status");
    block.push(1);
    block.push(b'0');
    block
}

#[tokio::test]
async fn a_goaway_finishes_the_stream_below_its_last_id_and_fails_the_one_above() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the bound address")
    );
    let connections = Arc::new(AtomicUsize::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only peer, ends with the runtime"
    )]
    tokio::spawn(serve_goaway_on_the_second_stream(
        listener,
        Arc::clone(&connections),
    ));
    let mut channel = super::connect_channel(&url)
        .await
        .expect("the peer accepts the dial");
    let mut other = channel.clone();
    let body = || tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0, 0, 0, 0, 0]))));
    let first = call(&mut channel, request("/smg.test.GoAway/First", body()));
    let second = async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        call(&mut other, request("/smg.test.GoAway/Second", body())).await
    };
    let (first, second) = tokio::time::timeout(
        Duration::from_secs(10),
        futures::future::join(first, second),
    )
    .await
    .expect("both calls end with the GOAWAY");
    let first = first.expect("the stream below the last id completes");
    assert_eq!(
        first.headers().get("grpc-status").map(|v| v.as_bytes()),
        Some(&b"0"[..])
    );
    let failure =
        tonic::Status::from_error(second.expect_err("the stream above the last id fails"));
    assert_eq!(failure.code(), tonic::Code::Internal, "{failure:?}");
    assert!(is_transport_failure(&failure), "{failure:?}");
    let third = tokio::time::timeout(
        Duration::from_secs(10),
        call(&mut channel, request("/smg.test.GoAway/Third", body())),
    )
    .await
    .expect("the call after the GOAWAY ends")
    .expect("the re-dialled connection answers");
    assert_eq!(third.status(), 200);
    assert_eq!(
        connections.load(Ordering::SeqCst),
        2,
        "the GOAWAY cost one re-dial"
    );
}

#[tokio::test]
async fn a_dropped_call_and_a_dropped_body_each_reset_their_stream() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let resets: Arc<Mutex<Vec<(String, h2::Reason)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::new(AtomicUsize::new(0));
    let (peer_resets, peer_seen) = (Arc::clone(&resets), Arc::clone(&seen));
    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer")]
    tokio::spawn(async move {
        let mut connection = h2::server::handshake(server_io)
            .await
            .expect("h2 handshake");
        while let Some(Ok((request, mut respond))) = connection.accept().await {
            let path = request.uri().path().to_owned();
            peer_seen.fetch_add(1, Ordering::SeqCst);
            let (resets, path_for_task) = (Arc::clone(&peer_resets), path.clone());
            #[expect(clippy::disallowed_methods, reason = "test-only h2 peer stream")]
            tokio::spawn(async move {
                let reason = if path_for_task.ends_with("/Call") {
                    poll_fn(|cx| respond.poll_reset(cx)).await
                } else {
                    let response = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("response");
                    let mut send = respond
                        .send_response(response, false)
                        .expect("send headers");
                    send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                        .expect("a first frame");
                    poll_fn(|cx| send.poll_reset(cx)).await
                };
                resets
                    .lock()
                    .expect("the peer's resets")
                    .push((path_for_task, reason.expect("the stream's reset")));
                drop(request);
            });
        }
    });
    let mut channel = channel_over(client_io, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let body = || tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0, 0, 0, 0, 0]))));
    let pending = call(&mut channel, request("/smg.test.Drop/Call", body()));
    let unanswered = tokio::time::timeout(Duration::from_millis(300), pending).await;
    assert!(unanswered.is_err(), "the peer holds the answer");
    let response = call(&mut channel, request("/smg.test.Drop/Body", body()))
        .await
        .expect("the peer's head");
    assert_eq!(response.status(), 200);
    drop(response);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while resets.lock().expect("the peer's resets").len() < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "both streams are reset within the deadline"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(seen.load(Ordering::SeqCst), 2);
    let mut resets = resets.lock().expect("the peer's resets").clone();
    resets.sort_by_key(|reset| reset.0.clone());
    assert_eq!(
        resets,
        vec![
            ("/smg.test.Drop/Body".to_owned(), h2::Reason::CANCEL),
            ("/smg.test.Drop/Call".to_owned(), h2::Reason::CANCEL),
        ]
    );
}

#[tokio::test]
async fn callers_behind_a_refused_dial_each_end_unavailable_at_once() {
    let refused = testing::refused_endpoint();
    let channel =
        Channel::unconnected(&refused.url, Duration::from_millis(200)).expect("a channel");
    let client =
        tokenspeed_proto::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
    let started = tokio::time::Instant::now();
    let calls = (0..8).map(|_| {
        let mut client = client.clone();
        async move {
            client
                .health_check(tonic::Request::new(tokenspeed_proto::HealthCheckRequest {}))
                .await
        }
    });
    let answers = tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(calls))
        .await
        .expect("every caller ends");
    for answer in answers {
        let status = answer.expect_err("nothing listens");
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
        assert!(!is_transport_failure(&status), "{status:?}");
        assert!(
            dial_failure_without_peer(&status).is_some_and(|text| !text.contains("127.0.0.1")),
            "{status:?}"
        );
    }
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "eight refused dials took {:?}",
        started.elapsed()
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn callers_behind_a_dial_that_times_out_share_its_failure() {
    let black_hole = testing::black_hole_endpoint().await;
    let timeout = Duration::from_millis(300);
    let channel = Channel::unconnected(&black_hole.url, timeout).expect("a channel");
    let client =
        tokenspeed_proto::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
    let started = tokio::time::Instant::now();
    let calls = (0..8).map(|_| {
        let mut client = client.clone();
        async move {
            client
                .health_check(tonic::Request::new(tokenspeed_proto::HealthCheckRequest {}))
                .await
        }
    });
    let answers = tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(calls))
        .await
        .expect("every caller ends");
    for answer in answers {
        let status = answer.expect_err("nothing answers the SYN");
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
        assert!(!is_transport_failure(&status), "{status:?}");
    }
    let elapsed = started.elapsed();
    assert!(elapsed >= timeout, "the dial did not time out: {elapsed:?}");
    assert!(
        elapsed < timeout * 3,
        "eight callers paid more than one connect timeout: {elapsed:?}"
    );
}

#[tokio::test]
async fn a_dropped_channel_ends_its_connection_task_and_closes_the_socket() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let metrics = tokio::runtime::Handle::current().metrics();
    let before = metrics.num_alive_tasks();
    let client = TokenSpeedSchedulerClient::connect(&peer.url)
        .await
        .expect("the peer accepts the dial");
    client.health_check().await.expect("the peer answers OK");
    assert_eq!(peer.connections(), 1);
    assert_eq!(
        metrics.num_alive_tasks(),
        before + 2,
        "the connection's task on each side"
    );
    drop(client);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while metrics.num_alive_tasks() > before {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the connection tasks end once the channel is gone"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    peer.stop().await;
}

#[tokio::test]
async fn a_keep_alive_timeout_under_a_call_is_unavailable() {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let pings = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only frame-level peer")]
    tokio::spawn(serve_frames(server_io, false, Arc::clone(&pings)));
    let mut channel = channel_over_with(
        client_io,
        STREAM_WINDOW,
        CONNECTION_WINDOW,
        Duration::from_millis(50),
        Duration::from_millis(50),
    )
    .await;
    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0, 0, 0, 0, 0]))));
    let failure = tokio::time::timeout(
        Duration::from_secs(5),
        call(&mut channel, request("/smg.test.Silent/Call", body)),
    )
    .await
    .expect("the call ends with the connection")
    .expect_err("the silent peer answers nothing");
    let status = tonic::Status::from_error(failure);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(status.message(), "keep-alive timed out");
    assert!(!is_transport_failure(&status), "{status:?}");
    assert!(is_keep_alive_timeout(&status), "{status:?}");
    assert!(!is_keep_alive_timeout(&tonic::Status::unavailable(
        "keep-alive timed out"
    )));
    assert!(pings.load(Ordering::SeqCst) >= 1, "a ping was sent");
}

struct Capture(Arc<Mutex<Vec<String>>>);

impl tracing::Subscriber for Capture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target().starts_with(env!("CARGO_CRATE_NAME"))
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Message(String);
        impl tracing::field::Visit for Message {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }
        let mut message = Message(String::new());
        event.record(&mut message);
        self.0
            .lock()
            .expect("the captured messages")
            .push(message.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

async fn logged(logs: &Mutex<Vec<String>>, text: &str) {
    let kept = || {
        logs.lock()
            .expect("the captured messages")
            .iter()
            .any(|m| m.contains(text))
    };
    let in_time = tokio::time::timeout(Duration::from_secs(5), async {
        while !kept() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(in_time.is_ok(), "{text:?} was not logged in time");
}

#[tokio::test]
async fn diagnostics_name_the_peer_without_the_url_userinfo() {
    use tracing::subscriber::NoSubscriber;

    let logs = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = tracing::subscriber::set_default(Capture(Arc::clone(&logs)));
    // While one dispatcher is registered, tracing asks only the default of the thread that reaches
    // a callsite first and keeps the answer; a second dispatcher makes it ask every registered one.
    let _second = tracing::Dispatch::new(NoSubscriber::default());
    let without_userinfo = |message: &str| !message.contains("secret") && !message.contains("user");
    let url = a_peer_that_ends_the_socket(SocketEnd::Close).await;
    let with_secret = url.replacen("http://", "grpc://user:secret@", 1);
    let client = TokenSpeedSchedulerClient::connect(&with_secret)
        .await
        .expect("the peer accepts the dial");
    logged(&logs, " gRPC server at 127.0.0.1:").await;
    let _ = client.health_check().await;
    logged(&logs, "the connection to 127.0.0.1:").await;
    let _ = client.health_check().await;
    logged(&logs, "re-dialled 127.0.0.1:").await;
    for message in logs.lock().expect("the captured messages").iter() {
        assert!(
            without_userinfo(message),
            "a log line carries the URL's userinfo: {message}"
        );
    }
    #[cfg(target_os = "linux")]
    {
        let black_hole = testing::black_hole_endpoint().await;
        let with_secret = black_hole.url.replacen("://", "://user:secret@", 1);
        let channel =
            Channel::unconnected(&with_secret, Duration::from_millis(300)).expect("a channel");
        let mut client =
            tokenspeed_proto::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel);
        let status = client
            .health_check(tonic::Request::new(tokenspeed_proto::HealthCheckRequest {}))
            .await
            .expect_err("a black-holed dial");
        assert!(
            status.message().contains("no connection to 127.0.0.1:"),
            "the connect timeout names the peer: {status:?}"
        );
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms"),
            "the connect timeout reads without the peer for a client: {status:?}"
        );
        assert!(
            without_userinfo(status.message()),
            "the connect timeout carries the URL's userinfo: {status:?}"
        );
    }
}

#[test]
fn a_refused_endpoint_holds_a_port_a_listener_may_bind_beside() {
    let refused = testing::refused_endpoint();
    let addr = refused
        .url
        .strip_prefix("grpc://")
        .and_then(|authority| authority.parse().ok())
        .expect("the endpoint's address");
    let taken = tokio::net::TcpSocket::new_v4()
        .expect("a TCP socket")
        .bind(addr)
        .expect_err("the port is held");
    assert_eq!(taken.kind(), io::ErrorKind::AddrInUse, "{taken}");
    let socket = tokio::net::TcpSocket::new_v4().expect("a TCP socket");
    socket.set_reuseaddr(true).expect("address reuse");
    socket.bind(addr).expect(
        "only a port a bind owns takes this: a dial never picks such a port as its own source",
    );
}

#[tokio::test]
async fn transport_hook_reports_dial_failure_handshake_reset_driver_exit_redial_and_ignores_drop() {
    let record = || {
        let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let seen = Arc::clone(&events);
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
            seen.lock().expect("events").push(state);
        })));
        (events, dial)
    };

    let refused = testing::refused_endpoint();
    let (events, dial) = record();
    assert!(
        super::connect_channel_with(&refused.url, Duration::from_millis(200), &dial)
            .await
            .is_err()
    );
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    let reset_url = a_peer_that_resets_the_handshake().await;
    let (events, dial) = record();
    let mut reset_ch =
        Channel::unconnected_with(&reset_url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    assert!(
        call(&mut reset_ch, request("/s/m", tonic::body::Body::empty()))
            .await
            .is_err()
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while events.lock().expect("events").is_empty() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "peer that resets during handshake must report Failed and never Connected"
    );

    let unavail_listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let unavail_url = format!(
        "http://{}",
        unavail_listener.local_addr().expect("local addr")
    );
    #[expect(clippy::disallowed_methods, reason = "test-only trailers-only peer")]
    let unavail_server = tokio::spawn(async move {
        let (io, _) = unavail_listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_req, mut respond))) = h2.accept().await {
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .header("grpc-status", "14")
                .body(())
                .expect("response");
            let _ = respond.send_response(reply, true);
        }
        let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
    });
    let (events, dial) = record();
    let mut unavail_ch =
        Channel::unconnected_with(&unavail_url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    let _ = call(&mut unavail_ch, request("/s/m", tonic::body::Body::empty())).await;
    assert!(
        events.lock().expect("events").is_empty(),
        "trailers-only UNAVAILABLE must not report Connected"
    );
    drop(unavail_ch);
    let _ = unavail_server.await;

    let peer = OkPeer::start("127.0.0.1:0").await;
    let (events, dial) = record();
    let mut ch = super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connected");
    let first = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("first ok");
    assert!(
        events.lock().expect("events").is_empty(),
        "headers alone must not fire Connected before a response body frame arrives"
    );
    drain_recv_body(first.into_body()).await;
    let second = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("second ok");
    drain_recv_body(second.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Connected],
        "Connected fires once per connection, not on every subsequent RPC"
    );

    let addr = peer.stop().await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while events.lock().expect("events").len() < 2 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Connected, TransportState::Failed],
        "server closing idle primary connection must fire Failed"
    );

    let restarted = OkPeer::start(addr.trim_start_matches("http://")).await;
    let redialed = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("redial ok");
    drain_recv_body(redialed.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Connected,
        ],
        "redial recovery must fire Connected again"
    );

    drop(ch);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Connected,
        ],
        "dropping Channel cleanly must not fire Failed"
    );
    let _ = restarted.stop().await;
}

async fn drain_recv_body(mut body: RecvBody) {
    while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        let _ = frame;
    }
}

#[tokio::test]
async fn transport_hook_ignores_non_200_response_head_without_grpc_status() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    #[expect(clippy::disallowed_methods, reason = "test-only proxy error peer")]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_req, mut respond))) = h2.accept().await {
            let reply = http::Response::builder()
                .status(503)
                .header("content-type", "text/html")
                .body(())
                .expect("response");
            if let Ok(mut send) = respond.send_response(reply, false) {
                let _ = send.send_data(Bytes::from_static(b"503 Service Unavailable"), true);
            }
        }
        let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
    });

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let mut ch = Channel::unconnected_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("503 response head");
    drain_recv_body(resp.into_body()).await;
    assert!(
        events.lock().expect("events").is_empty(),
        "HTTP 503 response without grpc-status must not fire Connected"
    );
    drop(ch);
    let _ = server.await;
}

#[tokio::test]
async fn transport_hook_does_not_report_connected_after_failed_for_dead_connection() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));

    let peer = OkPeer::start("127.0.0.1:0").await;
    let ch = super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connected");
    let dead_end = ch.shared.live().expect("live connection").end;
    let _ = peer.stop().await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while events.lock().expect("events").is_empty() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    ch.shared.notify(Some(&dead_end), TransportState::Connected);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "delayed Connected for a closed/failed connection must not undo Failed"
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only close-after-reply peer"
    )]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_req, mut respond))) = h2.accept().await {
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("response");
            let mut send = respond.send_response(reply, false).expect("headers");
            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                .expect("data");
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
            send.send_trailers(trailers).expect("trailers");
            h2.graceful_shutdown();
            let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
        }
    });
    let events2 = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen2 = Arc::clone(&events2);
    let dial2 = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen2.lock().expect("events").push(state);
    })));
    let mut ch2 =
        Channel::unconnected_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial2).expect("channel");
    let resp = call(&mut ch2, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("head");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while events2.lock().expect("events").is_empty() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(*events2.lock().expect("events"), [TransportState::Failed]);
    drain_recv_body(resp.into_body()).await;
    assert_eq!(
        *events2.lock().expect("events"),
        [TransportState::Failed],
        "draining buffered body after driver exit must not emit Connected after Failed"
    );
    drop(ch2);
    let _ = server.await;
}

#[tokio::test]
async fn transport_hook_goaway_refused_redial_invalidates_draining_connection_confirmation() {
    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let (send_data_tx, send_data_rx) = oneshot::channel::<()>();
    let (close_tx, close_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only GOAWAY draining peer")]
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("accept");
        drop(listener);
        let (mut reader, mut writer) = tokio::io::split(socket);
        let mut preface = [0u8; 24];
        reader.read_exact(&mut preface).await.expect("preface");
        write_frame(&mut writer, 0x4, 0, 0, &[]).await;
        let mut accepted = Vec::new();
        while accepted.len() < 2 {
            let (kind, flags, id, payload) = read_frame(&mut reader).await.expect("frame");
            match kind {
                0x4 if flags & 0x1 == 0 => write_frame(&mut writer, 0x4, 0x1, 0, &[]).await,
                0x6 if flags & 0x1 == 0 => write_frame(&mut writer, 0x6, 0x1, 0, &payload).await,
                0x1 => accepted.push(id),
                _ => {}
            }
        }
        let (stream_id, keep_alive_id) =
            (accepted[0].min(accepted[1]), accepted[0].max(accepted[1]));
        let mut goaway = keep_alive_id.to_be_bytes().to_vec();
        goaway.extend_from_slice(&0u32.to_be_bytes());
        write_frame(&mut writer, 0x7, 0, 0, &goaway).await;
        write_frame(&mut writer, 0x1, 0x4, stream_id, &[0x88]).await;
        write_frame(&mut writer, 0x1, 0x4, keep_alive_id, &[0x88]).await;
        let _ = send_data_rx.await;
        write_frame(&mut writer, 0x0, 0x0, stream_id, &[0, 0, 0, 0, 0]).await;
        let mut trailers = vec![0x00, 11];
        trailers.extend_from_slice(b"grpc-status");
        trailers.push(1);
        trailers.push(b'0');
        write_frame(&mut writer, 0x1, 0x5, stream_id, &trailers).await;
        let _ = close_rx.await;
    });

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let mut ch = super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("initial connect");
    let mut ch_b = ch.clone();
    let (resp1, _resp2) = tokio::join!(
        call(&mut ch, request("/s/m1", tonic::body::Body::empty())),
        call(&mut ch_b, request("/s/m2", tonic::body::Body::empty())),
    );
    let resp1 = resp1.expect("draining stream 1 headers");
    let _resp2 = _resp2.expect("draining stream 2 headers");
    let mut live = ch.shared.live().expect("draining live connection");
    assert!(
        poll_fn(|cx| live.requests.poll_ready(cx)).await.is_err(),
        "GOAWAY stops new streams on the draining connection"
    );
    assert!(events.lock().expect("events").is_empty());

    assert!(
        call(&mut ch, request("/s/m3", tonic::body::Body::empty()))
            .await
            .is_err(),
        "redial after GOAWAY is refused once listener dropped"
    );
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    let _ = send_data_tx.send(());
    let mut body1 = resp1.into_body();
    let frame = poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx))
        .await
        .expect("data frame")
        .expect("ok frame");
    assert!(frame.data_ref().is_some_and(|d| !d.is_empty()));
    drain_recv_body(body1).await;
    assert!(
        !live.end.closed.load(Ordering::Acquire),
        "second accepted stream keeps the draining connection alive through stream 1 trailers"
    );
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "delayed reply on draining connection must not emit Connected after failed redial"
    );

    let _ = close_tx.send(());
    drop(_resp2);
    drop(ch_b);
    drop(ch);
    let _ = server.await;
}

#[tokio::test]
async fn transport_hook_excludes_health_and_background_telemetry_paths() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let mut ch = super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connected");

    for path in [
        "/sglang.grpc.scheduler.SglangScheduler/SubscribeKvEvents",
        "/sglang.grpc.scheduler.SglangScheduler/HealthCheck",
        "/grpc.health.v1.Health/Check",
        "/grpc.health.v1.Health/Watch",
        "/sglang.grpc.scheduler.SglangScheduler/GetLoads",
        "/sglang.grpc.scheduler.SglangScheduler/Generate",
        "/vllm.grpc.engine.VllmEngine/Generate",
        "/trtllm.TrtllmService/Generate",
        "/tokenspeed.grpc.scheduler.TokenSpeedScheduler/Generate",
        "/mlx.grpc.engine.MlxEngine/Generate",
    ] {
        let resp = call(&mut ch, request(path, tonic::body::Body::empty()))
            .await
            .expect("excluded rpc ok");
        drain_recv_body(resp.into_body()).await;
        assert!(
            events.lock().expect("events").is_empty(),
            "{path} must not emit raw transport Connected"
        );
    }

    let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("foreground rpc ok");
    let mut body = resp.into_body();
    let first = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
        .await
        .expect("data frame")
        .expect("ok frame");
    assert!(first.data_ref().is_some_and(|d| !d.is_empty()));
    assert!(
        events.lock().expect("events").is_empty(),
        "raw DATA frame alone must not emit Connected before grpc-status: 0 trailers"
    );
    drain_recv_body(body).await;
    assert_eq!(*events.lock().expect("events"), [TransportState::Connected]);

    drop(ch);
    let _ = peer.stop().await;

    let err_listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let err_url = format!("http://{}", err_listener.local_addr().expect("local addr"));
    #[expect(clippy::disallowed_methods, reason = "test-only error-trailers peer")]
    let err_server = tokio::spawn(async move {
        let (io, _) = err_listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_req, mut respond))) = h2.accept().await {
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("response");
            let mut send = respond.send_response(reply, false).expect("headers");
            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                .expect("data");
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("14"));
            send.send_trailers(trailers).expect("trailers");
        }
        let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
    });
    let err_events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let err_seen = Arc::clone(&err_events);
    let err_dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        err_seen.lock().expect("events").push(state);
    })));
    let mut err_ch =
        Channel::unconnected_with(&err_url, DEFAULT_CONNECT_TIMEOUT, &err_dial).expect("channel");
    let resp = call(&mut err_ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("head");
    drain_recv_body(resp.into_body()).await;
    assert!(
        err_events.lock().expect("events").is_empty(),
        "DATA followed by non-OK grpc-status trailers must not emit Connected"
    );
    drop(err_ch);
    let _ = err_server.await;
}

#[tokio::test]
async fn transport_hook_requires_complete_grpc_frame_before_connected() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    #[expect(clippy::disallowed_methods, reason = "test-only framing peer")]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        let bodies: [&[&[u8]]; 5] = [
            &[&[0]],
            &[&[0, 0, 0, 0, 4, 0x0a]],
            &[&[0, 0, 0, 0, 0, 0x00]],
            &[&[1, 0, 0, 0, 0]],
            &[&[0, 0], &[0, 0, 2, 0x08], &[0x01]],
        ];
        for chunks in bodies {
            let Some(Ok((_req, mut respond))) = h2.accept().await else {
                break;
            };
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("response");
            let mut send = respond.send_response(reply, false).expect("headers");
            for chunk in chunks {
                send.send_data(Bytes::copy_from_slice(chunk), false)
                    .expect("data");
            }
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
            send.send_trailers(trailers).expect("trailers");
        }
        let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
    });

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let mut ch = Channel::unconnected_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");

    for label in [
        "1-byte truncated header",
        "truncated message payload",
        "complete frame plus trailing byte",
        "unexpected compression flag",
    ] {
        let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
            .await
            .expect("head");
        drain_recv_body(resp.into_body()).await;
        assert!(
            events.lock().expect("events").is_empty(),
            "{label} with grpc-status: 0 must not emit Connected"
        );
    }

    let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("valid head");
    drain_recv_body(resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Connected],
        "split complete gRPC frame with grpc-status: 0 must emit Connected"
    );

    drop(ch);
    let _ = server.await;
}

#[tokio::test]
async fn sibling_peer_affinity_follows_primary_across_dns_cutover() {
    use std::net::SocketAddr;

    use http_body_util::BodyExt as _;
    use tokio::sync::{mpsc, oneshot};

    use super::connection::test_hosts::HostOverride;

    async fn spawn_peer(
        tag: &'static str,
    ) -> (
        SocketAddr,
        Arc<Mutex<Vec<&'static str>>>,
        mpsc::UnboundedSender<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen);
        let (drop_primary_tx, mut drop_primary_rx) = mpsc::unbounded_channel();
        #[expect(clippy::disallowed_methods, reason = "test peer for DNS cutover")]
        tokio::spawn(async move {
            let mut conn_idx = 0usize;
            while let Ok((io, _)) = listener.accept().await {
                conn_idx += 1;
                let seen_conn = Arc::clone(&seen_srv);
                let mut kill_rx = if conn_idx == 1 {
                    let (kill_tx, kill_rx) = oneshot::channel();
                    let mut drop_rx =
                        std::mem::replace(&mut drop_primary_rx, mpsc::unbounded_channel().1);
                    #[expect(clippy::disallowed_methods, reason = "test primary drop trigger")]
                    tokio::spawn(async move {
                        let _ = drop_rx.recv().await;
                        let _ = kill_tx.send(());
                    });
                    Some(kill_rx)
                } else {
                    None
                };
                #[expect(clippy::disallowed_methods, reason = "test h2 connection handler")]
                tokio::spawn(async move {
                    let Ok(mut h2) = h2::server::handshake(io).await else {
                        return;
                    };
                    let mut held_streams = Vec::new();
                    loop {
                        let kill = async {
                            match kill_rx.as_mut() {
                                Some(rx) => {
                                    let _ = rx.await;
                                }
                                None => std::future::pending::<()>().await,
                            }
                        };
                        tokio::select! {
                            () = kill => break,
                            next = h2.accept() => {
                                let Some(Ok((req, mut respond))) = next else { break };
                                let path = req.uri().path().to_owned();
                                if path.ends_with("/Hold") {
                                    seen_conn.lock().expect("seen").push(tag);
                                    let reply = http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .body(())
                                        .expect("response");
                                    if let Ok(mut send) = respond.send_response(reply, false) {
                                        let _ = send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false);
                                        held_streams.push(send);
                                    }
                                } else {
                                    seen_conn.lock().expect("seen").push(tag);
                                    let reply = http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header(super::INSTANCE_ID_METADATA_KEY, tag)
                                        .header("grpc-status", "0")
                                        .body(())
                                        .expect("response");
                                    let _ = respond.send_response(reply, true);
                                }
                            }
                        }
                    }
                });
            }
        });
        (addr, seen, drop_primary_tx)
    }

    let (addr_a, seen_a, drop_primary_a) = spawn_peer("A").await;
    let (addr_b, seen_b, _drop_b) = spawn_peer("B").await;
    let dns = HostOverride::bind("peer-affinity.test", vec![addr_a]);

    let mut primary = Channel::unconnected("grpc://peer-affinity.test:80", DEFAULT_CONNECT_TIMEOUT)
        .expect("primary");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to A");
    assert_eq!(*seen_a.lock().expect("seen_a"), ["A"]);

    // Flip DNS to B while primary is still live on A: sibling must pin to A.
    dns.set(vec![addr_b]);
    let (mut sibling, _) = primary
        .kv_channel(None, None)
        .await
        .expect("verified sibling on A");
    let resp = call(&mut sibling, request("/s/Hold", tonic::body::Body::empty()))
        .await
        .expect("sibling opens stream on A");
    let mut body = resp.into_body();
    let first = body.frame().await.expect("first frame").expect("ok frame");
    assert!(first.is_data());
    assert!(
        seen_a.lock().expect("seen_a").len() >= 2,
        "sibling must dial primary's live peer A even after DNS moved to B"
    );
    assert!(
        seen_b.lock().expect("seen_b").is_empty(),
        "sibling must not dial B while primary is on A"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(50), body.frame())
            .await
            .is_err(),
        "sibling stream on A must stay open until primary moves to B"
    );

    // Drop primary on A and make a primary call so primary redials to B.
    let _ = drop_primary_a.send(());
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
                .await
                .is_ok()
                && !seen_b.lock().expect("seen_b").is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("primary redials to B");

    // Primary moving to B must immediately abort the stale sibling stream on A.
    let aborted = tokio::time::timeout(Duration::from_secs(5), body.frame())
        .await
        .expect("stale sibling stream must terminate promptly when primary moves to B");
    assert!(
        matches!(aborted, Some(Err(_)) | None),
        "stale sibling stream on A must end with error after primary moved to B: {aborted:?}"
    );

    // Re-verifying after primary moved to B emits one-shot OutOfRange, then dials B directly.
    let _ = primary.kv_channel(None, None).await;
    let (mut sibling_b, _) = primary
        .kv_channel(None, None)
        .await
        .expect("verified sibling on B");
    call(
        &mut sibling_b,
        request("/s/Ping", tonic::body::Body::empty()),
    )
    .await
    .expect("sibling reconnects to B");
    assert!(seen_b.lock().expect("seen_b").len() >= 2);
}

#[tokio::test]
async fn sibling_redial_logs_kv_events_label_distinct_from_primary() {
    use tracing::subscriber::NoSubscriber;

    let logs = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = tracing::subscriber::set_default(Capture(Arc::clone(&logs)));
    let _second = tracing::Dispatch::new(NoSubscriber::default());

    let url = a_peer_that_ends_the_socket(SocketEnd::Close).await;
    let mut primary = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("channel");
    let _ = call(&mut primary, request("/s/Ping", tonic::body::Body::empty())).await;
    let _ = call(&mut primary, request("/s/Ping", tonic::body::Body::empty())).await;
    logged(&logs, "(primary) after its connection ended").await;

    // Keep primary alive on a healthy peer, while closing the first sibling socket so sibling redials.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server for sibling redial log"
    )]
    tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let close_after_first = idx == 2;
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                let mut served = 0usize;
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    served += 1;
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "peer")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                    if close_after_first && served >= 2 {
                        h2.graceful_shutdown();
                        let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
                        break;
                    }
                }
            });
        }
    });
    let mut primary =
        Channel::unconnected(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT).expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary live");
    let (mut sibling, _) = primary
        .kv_channel(None, None)
        .await
        .expect("sibling first dial");
    call(&mut sibling, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("sibling answers then server closes it");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let _ = primary.kv_channel(None, None).await;
            if logs
                .lock()
                .expect("logs")
                .iter()
                .any(|l| l.contains("(kv events) after its connection ended"))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("sibling redial must log (kv events) label");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn sibling_prepare_completes_across_blackholed_first_address() {
    use std::net::SocketAddr;

    use super::connection::test_hosts::HostOverride;

    let black_hole = testing::black_hole_endpoint().await;
    let black_addr: SocketAddr = black_hole
        .url
        .strip_prefix("grpc://")
        .expect("scheme")
        .parse()
        .expect("black hole addr");
    let healthy = OkPeer::start("127.0.0.1:0").await;
    let healthy_addr: SocketAddr = healthy
        .url
        .strip_prefix("http://")
        .expect("scheme")
        .parse()
        .expect("healthy addr");
    let _dns = HostOverride::bind("blackhole-sibling.test", vec![black_addr, healthy_addr]);

    // 1.2 s connect_timeout across 2 addresses -> 600 ms per address (> 300 ms RPC deadline).
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let channel = Channel::unconnected_with(
        "grpc://blackhole-sibling.test:80",
        Duration::from_millis(1_200),
        &dial,
    )
    .expect("channel");
    assert!(
        channel
            .prepare_sibling()
            .await
            .expect(
                "prepare_sibling must fail over past blackholed first address to healthy second"
            )
            .is_isolated(),
        "real TCP channel with primary transport hook must report isolated sibling"
    );

    // Once prepared, an RPC under a tight 300 ms deadline succeeds immediately on the sibling.
    let (mut sibling, _) = channel
        .kv_channel(None, None)
        .await
        .expect("prepared sibling channel");
    tokio::time::timeout(
        Duration::from_millis(300),
        call(&mut sibling, request("/s/Ping", tonic::body::Body::empty())),
    )
    .await
    .expect("RPC after prepare_sibling must finish within tight deadline")
    .expect("RPC ok");
}

#[tokio::test]
async fn sibling_refuses_unpinned_dial_when_primary_is_closed() {
    use super::connection::test_hosts::HostOverride;

    let peer_a = OkPeer::start("127.0.0.1:0").await;
    let addr_a: std::net::SocketAddr = peer_a
        .url
        .strip_prefix("http://")
        .expect("scheme")
        .parse()
        .expect("addr a");
    let peer_b = OkPeer::start("127.0.0.1:0").await;
    let addr_b: std::net::SocketAddr = peer_b
        .url
        .strip_prefix("http://")
        .expect("scheme")
        .parse()
        .expect("addr b");
    let dns = HostOverride::bind("closed-primary-sibling.test", vec![addr_a]);

    let mut primary = Channel::unconnected(
        "grpc://closed-primary-sibling.test:80",
        DEFAULT_CONNECT_TIMEOUT,
    )
    .expect("primary");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to A");

    // Simulate primary connection closing while DNS moves to peer B.
    primary
        .shared
        .live()
        .expect("live primary")
        .end
        .closed
        .store(true, Ordering::Release);
    dns.set(vec![addr_b]);

    let mut sibling = Channel {
        shared: primary.shared.sibling(),
        policy: primary.policy.clone(),
    };
    let res = call(&mut sibling, request("/s/Ping", tonic::body::Body::empty())).await;
    assert!(
        res.is_err(),
        "sibling must refuse to dial unpinned to peer B while primary is closed: {res:?}"
    );
    assert_eq!(
        peer_b.requests.load(Ordering::Acquire),
        0,
        "peer B must receive zero calls from an unpinned sibling dial while primary is closed"
    );
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "hooked channel aborted")]
fn abort_stale_live_panics_on_hooked_primary_in_debug() {
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let primary = Channel::unconnected_with("grpc://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");
    primary.shared.abort_stale_live();
}

#[tokio::test]
async fn pending_sibling_call_refuses_unverified_redial_after_primary_redials() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    let prep = primary.prepare_sibling().await.expect("prepare isolated");
    assert!(prep.is_isolated());
    let (mut sibling, _) = primary
        .kv_channel(Some(true), Some(prep))
        .await
        .expect("verified sibling selected");
    let sibling_dials_before = sibling.shared.dials.load(Ordering::Acquire);
    assert_eq!(sibling_dials_before, 1);

    // Primary redials behind the same address after kv_channel() returned the sibling handle
    // but before Channel::call reaches ready(): dial resets mode to Unverified and aborts the
    // verified sibling socket.
    peer.connections
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(0)
        .abort();
    primary
        .shared
        .live()
        .expect("live primary")
        .end
        .closed
        .store(true, Ordering::Release);
    if call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .is_err()
    {
        call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
            .await
            .expect("primary redials");
    }
    assert!(
        primary.shared.dials.load(Ordering::Acquire) >= 2,
        "primary must have redialed"
    );

    // The pending call on the previously selected sibling handle MUST NOT dial a fresh unverified
    // sibling connection; it must fail with Unavailable so the caller retries preparation.
    let res = call(
        &mut sibling,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await;
    assert!(
        res.is_err(),
        "pending sibling call after primary redial must fail instead of dialing unverified sibling: {res:?}"
    );
    assert_eq!(
        sibling.shared.dials.load(Ordering::Acquire),
        sibling_dials_before,
        "pending sibling call must never redial without identity verification"
    );
}

#[tokio::test]
async fn pending_sibling_call_rejects_reverified_new_primary_generation() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    let prep = primary.prepare_sibling().await.expect("prepare gen 1");
    assert!(prep.is_isolated());
    let (mut stale_sibling, _) = primary
        .kv_channel(Some(true), Some(prep))
        .await
        .expect("verified sibling on gen 1");

    // Primary redials behind the same address, then another subscriber re-verifies a fresh
    // sibling so mode returns to Verified with a live sibling socket on generation 2.
    peer.connections
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(0)
        .abort();
    primary
        .shared
        .live()
        .expect("live primary")
        .end
        .closed
        .store(true, Ordering::Release);
    if call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .is_err()
    {
        call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
            .await
            .expect("primary redials");
    }
    assert!(primary
        .prepare_sibling()
        .await
        .expect("re-verify gen 2")
        .is_isolated());

    // The pending sibling handle from generation 1 must be rejected even though generation 2 is
    // now Verified with a live sibling socket.
    let res = call(
        &mut stale_sibling,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await;
    assert!(
        res.is_err(),
        "stale generation-1 sibling handle must fail so caller retries preparation: {res:?}"
    );
}

#[tokio::test]
async fn prepare_sibling_reports_out_of_range_on_instance_change_even_when_sibling_refused() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
    let handles_srv = Arc::clone(&handles);
    #[expect(
        clippy::disallowed_methods,
        reason = "test VIP server that refuses sibling on pod B"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            // Conn 1-2: pod-a (primary + sibling). Conn 3: pod-b primary. Conn 4+: refused.
            if idx >= 4 {
                drop(io);
                continue;
            }
            let id = if idx <= 2 { "pod-a" } else { "pod-b" };
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            let h = tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
            handles_srv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(h);
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    assert!(primary
        .prepare_sibling()
        .await
        .expect("prepare pod-a")
        .is_isolated());

    // Cut pod-a primary so the next primary call redials onto pod-b (conn 3).
    handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(0)
        .abort();
    primary
        .shared
        .live()
        .expect("live primary")
        .end
        .closed
        .store(true, Ordering::Release);
    if call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .is_err()
    {
        call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
            .await
            .expect("primary redials to pod-b");
    }

    // Even though pod-b refuses sibling connections (conn 4+), prepare_sibling must still report
    // OutOfRange for the instance change detected on primary so callers retire pod-a state.
    let err = primary
        .prepare_sibling()
        .await
        .expect_err("instance change must report OutOfRange");
    assert_eq!(
        err.code(),
        tonic::Code::OutOfRange,
        "sibling refusal must not mask primary instance change OutOfRange: {err:?}"
    );
    assert_eq!(
        primary
            .prepare_sibling()
            .await
            .map(super::KvChannelPrep::is_isolated)
            .map_err(|e| e.code()),
        Ok(false),
        "refused sibling probe must fall back to shared primary channel"
    );
    accept_task.abort();
}

#[tokio::test]
async fn direct_kv_subscription_rejects_unverified_replacement_after_same_vip_redial() {
    use std::sync::PoisonError;

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handles: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
    let handles_srv = Arc::clone(&handles);
    let (entered_tx, entered_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let gate = Arc::new(Mutex::new(Some((entered_tx, release_rx))));
    let gate_srv = Arc::clone(&gate);
    #[expect(clippy::disallowed_methods, reason = "test same-VIP redial server")]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let gate_conn = Arc::clone(&gate_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            let h = tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                let mut held = Vec::new();
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    if conn_idx == 2 {
                        let gate_pair = gate_conn
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take();
                        if let Some((tx, rx)) = gate_pair {
                            let _ = tx.send(());
                            held.push(respond);
                            let _ = rx.await;
                            break;
                        }
                    }
                    let id = if conn_idx == 1 { "pod-a" } else { "pod-b" };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
            handles_srv
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(h);
        }
    });

    let mut primary =
        Channel::unconnected(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT).expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to pod-a");

    let sub_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test direct KV subscription")]
    let sub_task = tokio::spawn(async move { sub_ch.kv_channel(Some(true), None).await });

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("sibling probe entered")
        .expect("entered signal");

    // Cut pod-a primary and redial behind the same VIP onto pod-b while sibling probe is paused.
    handles
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(0)
        .abort();
    primary
        .shared
        .live()
        .expect("live primary")
        .end
        .closed
        .store(true, Ordering::Release);
    if call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .is_err()
    {
        call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
            .await
            .expect("primary redials to pod-b");
    }

    let err = tokio::time::timeout(Duration::from_secs(5), sub_task)
        .await
        .expect("direct subscription finishes")
        .expect("direct subscription joins")
        .map(|_| ())
        .expect_err("direct KV subscription must reject unverified replacement primary after same-VIP redial");
    assert_eq!(
        err.code(),
        tonic::Code::Unavailable,
        "same-VIP redial mid-probe must return Unavailable to force re-verification: {err:?}"
    );

    let retry_err = primary
        .kv_channel(Some(true), None)
        .await
        .map(|_| ())
        .expect_err("retry against pod-b must report instance change");
    assert_eq!(
        retry_err.code(),
        tonic::Code::OutOfRange,
        "re-verification against pod-b must emit OutOfRange before cursor replay: {retry_err:?}"
    );

    drop(release_tx);
    accept_task.abort();
    for h in handles
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .drain(..)
    {
        h.abort();
    }
}

#[tokio::test]
async fn late_sibling_probe_failure_cannot_teardown_verified_sibling() {
    use std::sync::PoisonError;

    use http_body_util::BodyExt as _;
    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (entered_tx, entered_rx) = oneshot::channel();
    let (fail_tx, fail_rx) = oneshot::channel::<()>();
    let (finish_hold_tx, finish_hold_rx) = oneshot::channel::<()>();
    let probe_gate = Arc::new(Mutex::new(Some((entered_tx, fail_rx))));
    let hold_gate = Arc::new(Mutex::new(Some(finish_hold_rx)));
    let probe_gate_srv = Arc::clone(&probe_gate);
    let hold_gate_srv = Arc::clone(&hold_gate);
    #[expect(clippy::disallowed_methods, reason = "test concurrent probe server")]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let p_gate = Arc::clone(&probe_gate_srv);
            let h_gate = Arc::clone(&hold_gate_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                let mut sib_probes = 0usize;
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path().to_owned();
                    if conn_idx == 2 && path == "/grpc.health.v1.Health/Check" {
                        sib_probes += 1;
                        if sib_probes == 1 {
                            if let Some((tx, rx)) =
                                p_gate.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                let _ = tx.send(());
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "delayed probe reset"
                                )]
                                tokio::spawn(async move {
                                    let _ = rx.await;
                                    respond.send_reset(h2::Reason::CANCEL);
                                });
                                continue;
                            }
                        }
                    }
                    if path.ends_with("/Hold") {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(&[0; 5]), false);
                            let rx = h_gate.lock().unwrap_or_else(PoisonError::into_inner).take();
                            #[expect(clippy::disallowed_methods, reason = "held test stream")]
                            tokio::spawn(async move {
                                if let Some(rx) = rx {
                                    let _ = rx.await;
                                }
                                let _ = send.send_data(Bytes::from_static(&[0; 5]), false);
                                let mut trailers = http::HeaderMap::new();
                                trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                                let _ = send.send_trailers(trailers);
                            });
                        }
                        continue;
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects");

    let ch1 = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test late-failing probe task")]
    let late = tokio::spawn(async move { ch1.kv_channel(Some(true), None).await });

    tokio::time::timeout(Duration::from_secs(5), entered_rx)
        .await
        .expect("probe 1 entered")
        .expect("entered signal");

    let (mut verified, _) = primary
        .kv_channel(Some(true), None)
        .await
        .expect("caller 2 verifies sibling");
    assert!(
        !Arc::ptr_eq(&verified.shared, &primary.shared),
        "caller 2 must isolate onto the sibling"
    );
    assert_eq!(verified.shared.dials.load(Ordering::Acquire), 1);

    let hold_resp = call(
        &mut verified,
        request("/s/Hold", tonic::body::Body::empty()),
    )
    .await
    .expect("verified sibling opens stream");
    let mut body = hold_resp.into_body();
    let frame1 = body.frame().await.expect("frame 1").expect("ok frame 1");
    assert!(frame1.is_data());

    let _ = fail_tx.send(());
    let late_res = tokio::time::timeout(Duration::from_secs(5), late)
        .await
        .expect("late probe finishes")
        .expect("late probe joins")
        .map(|_| ());
    assert!(
        late_res.is_ok(),
        "late probe failure must complete cleanly without error: {late_res:?}"
    );

    assert!(
        primary.shared.peer().mode == super::SiblingMode::Verified,
        "late probe failure must not overwrite Verified mode with Shared"
    );

    let _ = finish_hold_tx.send(());
    let frame2 = tokio::time::timeout(Duration::from_secs(5), body.frame())
        .await
        .expect("second frame arrives on verified sibling stream")
        .expect("stream not terminated early")
        .expect("verified sibling stream must not be aborted by late probe failure");
    assert!(frame2.is_data());

    call(
        &mut verified,
        request("/s/Ping", tonic::body::Body::empty()),
    )
    .await
    .expect("verified sibling stays healthy for subsequent calls");
    assert_eq!(
        verified.shared.dials.load(Ordering::Acquire),
        1,
        "verified sibling must not be torn down or redialed"
    );

    accept_task.abort();
}

#[tokio::test]
async fn transient_sibling_probe_error_logs_redacted_peer_and_retries_isolation() {
    use tracing::subscriber::NoSubscriber;

    let logs = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = tracing::subscriber::set_default(Capture(Arc::clone(&logs)));
    let _second = tracing::Dispatch::new(NoSubscriber::default());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server with transient sibling refusal"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            if idx == 2 {
                drop(io);
                continue;
            }
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let primary = Channel::unconnected_with(
        &format!("grpc://user:top-secret-pw@{addr}"),
        DEFAULT_CONNECT_TIMEOUT,
        &dial,
    )
    .expect("channel");

    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("transient sibling probe error must fall back cleanly to shared primary channel");
    assert!(
        !prep1.is_isolated(),
        "transient sibling probe error must fall back cleanly to shared primary channel"
    );
    let (round1, _) = primary
        .kv_channel(Some(true), Some(prep1))
        .await
        .expect("round 1 subscribe stays on primary");
    assert!(
        Arc::ptr_eq(&round1.shared, &primary.shared),
        "round 1 after Ok(false) prepare must subscribe on primary"
    );

    let prep2 = primary.prepare_sibling().await.expect(
        "subsequent prepare_sibling must retry and isolate after transient sibling probe error",
    );
    assert!(
        prep2.is_isolated(),
        "subsequent prepare_sibling must retry and isolate after transient sibling probe error"
    );
    let (round2, _) = primary
        .kv_channel(Some(true), Some(prep2))
        .await
        .expect("round 2 subscribe isolates on sibling");
    assert!(
        !Arc::ptr_eq(&round2.shared, &primary.shared),
        "round 2 after Ok(true) prepare must subscribe on isolated sibling"
    );

    let captured = logs.lock().expect("captured logs");
    let peer = addr.to_string();
    assert!(
        captured
            .iter()
            .any(|m| m.contains("KV sibling identity probe") && m.contains(&peer)),
        "transient probe failure must warn with redacted peer {peer}: {captured:?}"
    );
    for msg in captured.iter() {
        assert!(
            !msg.contains("top-secret-pw") && !msg.contains("user"),
            "log line must redact URL userinfo: {msg}"
        );
    }

    accept_task.abort();
}

#[tokio::test]
async fn stale_pod_a_sibling_probe_after_goaway_cannot_verify_replaced_pod_b_socket() {
    use std::{sync::PoisonError, task::Waker};

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (p1_entered_tx, p1_entered_rx) = oneshot::channel::<()>();
    let (p1_release_tx, p1_release_rx) = oneshot::channel::<()>();
    let (p2_entered_tx, p2_entered_rx) = oneshot::channel::<()>();
    let (p2_release_tx, p2_release_rx) = oneshot::channel::<()>();
    let p1_gate = Arc::new(Mutex::new(Some((p1_entered_tx, p1_release_rx))));
    let p2_gate = Arc::new(Mutex::new(Some((p2_entered_tx, p2_release_rx))));
    let p1_gate_srv = Arc::clone(&p1_gate);
    let p2_gate_srv = Arc::clone(&p2_gate);

    #[expect(clippy::disallowed_methods, reason = "test GOAWAY pod-swap VIP server")]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let g1 = Arc::clone(&p1_gate_srv);
            let g2 = Arc::clone(&p2_gate_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let is_health = req.uri().path() == "/grpc.health.v1.Health/Check";
                    if conn_idx == 2 && is_health {
                        if let Some((entered_tx, release_rx)) =
                            g1.lock().unwrap_or_else(PoisonError::into_inner).take()
                        {
                            #[expect(
                                clippy::disallowed_methods,
                                reason = "draining pod-a sibling probe after GOAWAY"
                            )]
                            tokio::spawn(async move {
                                let _ = release_rx.await;
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(reply, true);
                            });
                            h2.graceful_shutdown();
                            let _ = entered_tx.send(());
                            continue;
                        }
                    }
                    if conn_idx == 3 && is_health {
                        if let Some((entered_tx, release_rx)) =
                            g2.lock().unwrap_or_else(PoisonError::into_inner).take()
                        {
                            let _ = entered_tx.send(());
                            #[expect(
                                clippy::disallowed_methods,
                                reason = "pod-b replacement sibling probe"
                            )]
                            tokio::spawn(async move {
                                let _ = release_rx.await;
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header(super::INSTANCE_ID_METADATA_KEY, "pod-b")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(reply, true);
                            });
                            continue;
                        }
                    }
                    let id = if conn_idx <= 2 { "pod-a" } else { "pod-b" };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to pod-a");

    let ch1 = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test concurrent sibling probe 1")]
    let probe1 = tokio::spawn(async move { ch1.prepare_sibling().await });

    tokio::time::timeout(Duration::from_secs(5), p1_entered_rx)
        .await
        .expect("probe 1 reached pod-a sibling")
        .expect("p1 entered");

    // Wait until the client h2 driver observes the GOAWAY on conn 2 so probe 2 dials conn 3 (pod-b).
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = primary
                .shared
                .peer()
                .sibling
                .as_ref()
                .and_then(|s| s.live())
                .is_some_and(|mut c| {
                    let mut cx = Context::from_waker(Waker::noop());
                    matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
                });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on pod-a sibling");

    let primary_end = primary.shared.live().expect("primary conn 1 live").end;
    let peer = primary_end.peer_addr.get().copied();
    let (gen, cur, conn2_end) = {
        let g = primary.shared.peer();
        let cur = Arc::clone(g.sibling.as_ref().expect("sibling allocated"));
        let conn2_end = cur.live().expect("conn 2 live").end;
        (g.gen, cur, conn2_end)
    };

    let ch2 = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test concurrent sibling probe 2")]
    let probe2 = tokio::spawn(async move { ch2.prepare_sibling().await });

    tokio::time::timeout(Duration::from_secs(5), p2_entered_rx)
        .await
        .expect("probe 2 replaced sibling socket with pod-b")
        .expect("p2 entered");

    // Keep pod-a's displaced probe pending: displacement must abort conn 2 without waiting 10s.
    let res1 = tokio::time::timeout(Duration::from_secs(1), probe1)
        .await
        .expect(
            "displaced unverified probe 1 must abort promptly instead of waiting connect_timeout",
        )
        .expect("probe 1 joins")
        .expect("probe 1 result");
    assert!(
        !res1.is_isolated(),
        "stale pod-a probe after GOAWAY must not report isolated sibling"
    );
    assert!(
        conn2_end.closed.load(Ordering::Acquire),
        "displaced unverified conn 2 driver must be aborted on replacement"
    );
    assert!(
        primary.shared.peer().mode != super::SiblingMode::Verified,
        "displaced pod-a probe must not mark replaced pod-b sibling Verified"
    );
    let pod_a = http::HeaderValue::from_static("pod-a");
    let stale_ok = primary.shared.finish_sibling_probe(
        &primary_end,
        gen,
        peer,
        &cur,
        &pod_a,
        Some(&conn2_end),
        Ok(Some(pod_a.clone())),
    );
    assert!(
        stale_ok.is_none(),
        "stale pod-a matching ID must not verify replaced pod-b socket"
    );
    assert!(
        primary.shared.peer().mode != super::SiblingMode::Verified,
        "stale pod-a probe completion must not mark replaced pod-b sibling Verified"
    );

    // Release pod-b's probe: mismatch must transition mode to Shared and tear down pod-b's socket.
    let _ = p2_release_tx.send(());
    let res2 = tokio::time::timeout(Duration::from_secs(5), probe2)
        .await
        .expect("probe 2 finishes")
        .expect("probe 2 joins")
        .expect("probe 2 result");
    assert!(
        !res2.is_isolated(),
        "pod-b replacement mismatch must fall back to shared primary"
    );
    {
        let g = primary.shared.peer();
        assert!(
            g.mode == super::SiblingMode::Shared,
            "pod-b mismatch must cache Shared mode"
        );
        assert!(
            g.sibling.is_none(),
            "pod-b sibling socket must be torn down after mismatch"
        );
    }

    drop(p1_release_tx);
    accept_task.abort();
}

#[tokio::test]
async fn transient_fallback_skips_redundant_primary_probe_on_unchanged_generation() {
    let primary_probes = Arc::new(AtomicUsize::new(0));
    let primary_probes_srv = Arc::clone(&primary_probes);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    #[expect(
        clippy::disallowed_methods,
        reason = "test server with slow primary probe and transient sibling refusal"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            if conn_idx == 2 {
                drop(io);
                continue;
            }
            let probes = Arc::clone(&primary_probes_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let is_health = req.uri().path() == "/grpc.health.v1.Health/Check";
                    if conn_idx == 1 && is_health {
                        probes.fetch_add(1, Ordering::AcqRel);
                        tokio::time::sleep(Duration::from_millis(350)).await;
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");

    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("prepare falls back on transient sibling refusal");
    assert!(
        !prep1.is_isolated(),
        "transient sibling refusal must fall back to shared primary"
    );
    assert_eq!(
        primary_probes.load(Ordering::Acquire),
        1,
        "prepare_sibling probed primary once"
    );

    // Subscribe on the unchanged primary generation must NOT repeat the 350 ms primary probe, so
    // it completes well inside a tight 150 ms subscribe deadline.
    let (sub_ch, _) = tokio::time::timeout(
        Duration::from_millis(150),
        primary.kv_channel(Some(true), Some(prep1)),
    )
    .await
    .expect("prepared fallback subscription must not time out repeating the primary identity probe")
    .expect("fallback subscription succeeds on primary");
    assert!(
        Arc::ptr_eq(&sub_ch.shared, &primary.shared),
        "fallback subscription must stay on primary"
    );
    assert_eq!(
        primary_probes.load(Ordering::Acquire),
        1,
        "prepared fallback subscription must not repeat primary identity probe on unchanged generation"
    );

    // A subsequent prepare_sibling still retries isolation and isolates once sibling accepts.
    let prep2 = primary
        .prepare_sibling()
        .await
        .expect("subsequent prepare retries isolation");
    assert!(
        prep2.is_isolated(),
        "subsequent prepare_sibling must retry and isolate after transient fallback"
    );
    let (iso_ch, _) = primary
        .kv_channel(Some(true), Some(prep2))
        .await
        .expect("subsequent subscribe isolates on sibling");
    assert!(
        !Arc::ptr_eq(&iso_ch.shared, &primary.shared),
        "subsequent prepared subscribe must isolate on sibling"
    );

    accept_task.abort();
}

#[tokio::test]
async fn concurrent_loads_only_call_cannot_steal_or_mismatch_prepared_transport_verdict() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    #[expect(
        clippy::disallowed_methods,
        reason = "test server with transient sibling refusal for concurrent caller test"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            if conn_idx == 2 {
                drop(io);
                continue;
            }
            let id = if conn_idx >= 4 { "pod-b" } else { "pod-a" };
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");

    // Caller A prepares and hits transient sibling refusal -> shared primary verdict (false).
    let prep_a = primary
        .prepare_sibling()
        .await
        .expect("caller A prepare transient fallback");
    assert!(
        !prep_a.is_isolated(),
        "caller A gets shared primary verdict"
    );

    // Concurrent Caller B runs a loads-only subscription (which retries isolation onto conn 3
    // and marks the sibling Verified) before Caller A subscribes.
    let (loads_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("concurrent loads-only subscription");
    assert!(
        !Arc::ptr_eq(&loads_ch.shared, &primary.shared),
        "concurrent loads-only call independently verifies conn 3"
    );

    // Caller A's subscription must still use the primary matching its isolated == false verdict.
    let (ev_ch, _) = primary
        .kv_channel(Some(true), Some(prep_a))
        .await
        .expect("caller A subscribes");
    assert!(
        Arc::ptr_eq(&ev_ch.shared, &primary.shared),
        "concurrent loads-only call must not steal caller A's shared-primary verdict and flip caller A onto sibling"
    );

    // Converse: Caller C gets isolated == true, sibling drops before Caller C subscribes, and a
    // competing unprepared loads-only call hits a mismatched replacement sibling and flips mode
    // to Shared; Caller C must fail closed with Unavailable instead of subscribing on primary.
    let prep_c = primary
        .prepare_sibling()
        .await
        .expect("caller C prepares isolated sibling");
    assert!(prep_c.is_isolated());
    if let Some(sib) = primary.shared.peer().sibling.clone() {
        sib.abort_stale_live();
    }
    let (loads_fallback, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("competing loads-only call falls back to primary on mismatched replacement");
    assert!(
        Arc::ptr_eq(&loads_fallback.shared, &primary.shared),
        "competing loads-only call on mismatched replacement sibling must select primary"
    );
    assert!(
        primary.shared.peer().mode == super::SiblingMode::Shared,
        "competing loads-only mismatch must flip mode to Shared"
    );
    let err = primary
        .kv_channel(Some(true), Some(prep_c))
        .await
        .map(|_| ())
        .expect_err("caller C with isolated prep must fail closed after mode flips to Shared");
    assert_eq!(err.code(), tonic::Code::Unavailable);

    accept_task.abort();
}

#[tokio::test]
async fn draining_sibling_kv_stream_after_goaway_is_aborted_on_primary_switch() {
    use std::{sync::PoisonError, task::Waker};

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (primary1_drop_tx, primary1_drop_rx) = oneshot::channel::<()>();
    let (stream1_frame2_tx, stream1_frame2_rx) = oneshot::channel::<()>();
    let (stream1_hold_tx, stream1_hold_rx) = oneshot::channel::<()>();
    let (stream2_hold_tx, stream2_hold_rx) = oneshot::channel::<()>();
    let p1_drop = Arc::new(Mutex::new(Some(primary1_drop_rx)));
    let s1_gates = Arc::new(Mutex::new(Some((stream1_frame2_rx, stream1_hold_rx))));
    let s2_hold = Arc::new(Mutex::new(Some(stream2_hold_rx)));
    let p1_drop_srv = Arc::clone(&p1_drop);
    let s1_gates_srv = Arc::clone(&s1_gates);
    let s2_hold_srv = Arc::clone(&s2_hold);

    #[expect(
        clippy::disallowed_methods,
        reason = "test VIP server exercising sibling GOAWAY drain and primary failover"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let p1_rx = Arc::clone(&p1_drop_srv);
            let s1_rx = Arc::clone(&s1_gates_srv);
            let s2_rx = Arc::clone(&s2_hold_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                if conn_idx == 1 {
                    let mut drop_rx = p1_rx
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .expect("primary1 drop rx");
                    loop {
                        tokio::select! {
                            _ = &mut drop_rx => break,
                            next = h2.accept() => {
                                let Some(Ok((_req, mut respond))) = next else { break; };
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(reply, true);
                            }
                        }
                    }
                    return;
                }
                let id = if conn_idx <= 3 { "pod-a" } else { "pod-b" };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path();
                    if conn_idx == 2 && path == "/s/SubscribeKvEvents" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream1 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-batch-1"), false);
                            h2.graceful_shutdown();
                            if let Some((frame2_rx, hold_rx)) =
                                s1_rx.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "draining pod-a KV stream held open across GOAWAY"
                                )]
                                tokio::spawn(async move {
                                    if frame2_rx.await.is_ok() {
                                        let _ = send
                                            .send_data(Bytes::from_static(b"pod-a-batch-2"), false);
                                    }
                                    let _ = hold_rx.await;
                                });
                            }
                        }
                        continue;
                    }
                    if conn_idx == 3 && path == "/s/SubscribeLoads" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream2 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-loads-1"), false);
                            if let Some(hold_rx) =
                                s2_rx.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "replacement sibling stream held open across switch"
                                )]
                                tokio::spawn(async move {
                                    let _ = hold_rx.await;
                                    drop(send);
                                });
                            }
                        }
                        continue;
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to pod-a");

    // Subscription 1 verifies sibling conn 2 (pod-a) and opens an active KV stream.
    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("prepare isolated sibling on pod-a");
    assert!(prep1.is_isolated());
    let (mut sib1_ch, _) = primary
        .kv_channel(Some(true), Some(prep1))
        .await
        .expect("select verified sibling conn 2");
    assert!(!Arc::ptr_eq(&sib1_ch.shared, &primary.shared));
    let conn2_end = sib1_ch.shared.live().expect("conn 2 live").end;
    let resp1 = call(
        &mut sib1_ch,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await
    .expect("KV stream opens on conn 2");
    let mut body1 = resp1.into_body();
    let frame1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 1 arrives")
    .expect("frame 1 present")
    .expect("frame 1 ok");
    assert_eq!(
        frame1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-1"))
    );

    // Wait for client h2 driver to observe conn 2's graceful GOAWAY.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib1_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 2");

    // Second subscription redials sibling conn 3 (pod-a), displacing conn 2 while stream 1 drains.
    let (mut sib2_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("second subscription redials sibling conn 3");
    assert!(!Arc::ptr_eq(&sib2_ch.shared, &primary.shared));
    let conn3_end = sib2_ch.shared.live().expect("conn 3 live").end;
    assert!(
        !Arc::ptr_eq(&conn2_end, &conn3_end),
        "conn 3 must displace conn 2 in sibling live slot"
    );
    let resp2 = call(
        &mut sib2_ch,
        request("/s/SubscribeLoads", tonic::body::Body::empty()),
    )
    .await
    .expect("loads stream opens on conn 3");
    let mut body2 = resp2.into_body();
    let loads1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect("loads frame 1 arrives")
    .expect("loads frame 1 present")
    .expect("loads frame 1 ok");
    assert_eq!(
        loads1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-loads-1"))
    );

    // While primary stays on pod-a, conn 2's draining stream continues receiving frames.
    let _ = stream1_frame2_tx.send(());
    let frame2 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 2 drains cleanly while primary stays on pod-a")
    .expect("frame 2 present")
    .expect("frame 2 ok");
    assert_eq!(
        frame2.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-2"))
    );
    assert!(!conn2_end.closed.load(Ordering::Acquire));

    // Switch primary from pod-a (conn 1) to pod-b (conn 4).
    let primary1_end = primary.shared.live().expect("primary conn 1 live").end;
    let _ = primary1_drop_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), async {
        while !primary1_end.closed.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("primary conn 1 closed");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary redials to pod-b");

    // Both the displaced draining conn 2 stream and replacement conn 3 stream must abort now.
    let aborted1 = tokio::time::timeout(
        Duration::from_secs(2),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("displaced draining KV stream must be aborted when primary switches");
    assert!(
        matches!(aborted1, Some(Err(_))),
        "displaced draining KV stream must terminate with error on primary switch, got {aborted1:?}"
    );
    assert!(
        conn2_end.closed.load(Ordering::Acquire),
        "displaced sibling end must be closed after primary switch"
    );

    let aborted2 = tokio::time::timeout(
        Duration::from_secs(2),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect("replacement sibling stream must be aborted when primary switches");
    assert!(
        matches!(aborted2, Some(Err(_))),
        "replacement sibling stream must terminate with error on primary switch, got {aborted2:?}"
    );
    assert!(
        conn3_end.closed.load(Ordering::Acquire),
        "replacement sibling end must be closed after primary switch"
    );

    let err = primary
        .prepare_sibling()
        .await
        .expect_err("re-preparing on pod-b must report publisher change");
    assert_eq!(err.code(), tonic::Code::OutOfRange);

    drop((stream1_hold_tx, stream2_hold_tx));
    accept_task.abort();
}

#[tokio::test]
async fn verified_draining_sibling_survives_mismatched_replacement_until_primary_switch() {
    use std::{sync::PoisonError, task::Waker};

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (primary1_drop_tx, primary1_drop_rx) = oneshot::channel::<()>();
    let (stream1_frame2_tx, stream1_frame2_rx) = oneshot::channel::<()>();
    let (stream1_hold_tx, stream1_hold_rx) = oneshot::channel::<()>();
    let (conn3_closed_tx, conn3_closed_rx) = oneshot::channel::<()>();
    let p1_drop = Arc::new(Mutex::new(Some(primary1_drop_rx)));
    let s1_gates = Arc::new(Mutex::new(Some((stream1_frame2_rx, stream1_hold_rx))));
    let c3_closed = Arc::new(Mutex::new(Some(conn3_closed_tx)));
    let p1_drop_srv = Arc::clone(&p1_drop);
    let s1_gates_srv = Arc::clone(&s1_gates);
    let c3_closed_srv = Arc::clone(&c3_closed);

    #[expect(
        clippy::disallowed_methods,
        reason = "test VIP server exercising verified sibling drain across mismatched replacement"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let p1_rx = Arc::clone(&p1_drop_srv);
            let s1_rx = Arc::clone(&s1_gates_srv);
            let c3_tx = Arc::clone(&c3_closed_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                if conn_idx == 1 {
                    let mut drop_rx = p1_rx
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .expect("primary1 drop rx");
                    loop {
                        tokio::select! {
                            _ = &mut drop_rx => break,
                            next = h2.accept() => {
                                let Some(Ok((_req, mut respond))) = next else { break; };
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(reply, true);
                            }
                        }
                    }
                    return;
                }
                let id = if conn_idx == 2 { "pod-a" } else { "pod-b" };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    if conn_idx == 2 && req.uri().path() == "/s/SubscribeKvEvents" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream1 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-batch-1"), false);
                            h2.graceful_shutdown();
                            if let Some((frame2_rx, hold_rx)) =
                                s1_rx.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "draining pod-a KV stream held open across GOAWAY"
                                )]
                                tokio::spawn(async move {
                                    if frame2_rx.await.is_ok() {
                                        let _ = send
                                            .send_data(Bytes::from_static(b"pod-a-batch-2"), false);
                                    }
                                    let _ = hold_rx.await;
                                });
                            }
                        }
                        continue;
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
                if conn_idx == 3 {
                    if let Some(tx) = c3_tx.lock().unwrap_or_else(PoisonError::into_inner).take() {
                        let _ = tx.send(());
                    }
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to pod-a");

    // Subscription 1 verifies sibling conn 2 (pod-a) and opens an active KV stream.
    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("prepare isolated sibling on pod-a");
    assert!(prep1.is_isolated());
    let (mut sib1_ch, _) = primary
        .kv_channel(Some(true), Some(prep1))
        .await
        .expect("select verified sibling conn 2");
    assert!(!Arc::ptr_eq(&sib1_ch.shared, &primary.shared));
    let conn2_end = sib1_ch.shared.live().expect("conn 2 live").end;
    let resp1 = call(
        &mut sib1_ch,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await
    .expect("KV stream opens on conn 2");
    let mut body1 = resp1.into_body();
    let frame1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 1 arrives")
    .expect("frame 1 present")
    .expect("frame 1 ok");
    assert_eq!(
        frame1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-1"))
    );

    // Wait for client h2 driver to observe conn 2's graceful GOAWAY.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib1_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 2");

    // Replacement probe dials pod-b (mismatch) while primary stays on pod-a; only conn 3 aborts.
    let (fallback_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("mismatched replacement falls back to primary");
    assert!(Arc::ptr_eq(&fallback_ch.shared, &primary.shared));
    {
        let g = primary.shared.peer();
        assert!(g.mode == super::SiblingMode::Shared);
        assert!(g.sibling.is_none());
    }
    tokio::time::timeout(Duration::from_secs(5), conn3_closed_rx)
        .await
        .expect("rejected pod-b replacement conn 3 must abort promptly")
        .expect("conn 3 closed signal");

    // Pod-a's already-verified draining stream must survive and receive its next frame.
    let _ = stream1_frame2_tx.send(());
    let frame2 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 2 must arrive while primary stays on pod-a")
    .expect("frame 2 present")
    .expect("verified draining KV stream must survive mismatched replacement probe");
    assert_eq!(
        frame2.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-2"))
    );
    assert!(!conn2_end.closed.load(Ordering::Acquire));

    // A subsequent primary switch to pod-b must still abort pod-a's draining stream.
    let primary1_end = primary.shared.live().expect("primary conn 1 live").end;
    let _ = primary1_drop_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), async {
        while !primary1_end.closed.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("primary conn 1 closed");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary redials to pod-b");

    let aborted1 = tokio::time::timeout(
        Duration::from_secs(2),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("verified draining KV stream must abort when primary switches");
    assert!(
        matches!(aborted1, Some(Err(_))),
        "verified draining KV stream must terminate with error on primary switch, got {aborted1:?}"
    );
    assert!(
        conn2_end.closed.load(Ordering::Acquire),
        "verified draining sibling end must be closed after primary switch"
    );

    let err = primary
        .prepare_sibling()
        .await
        .expect_err("re-preparing on pod-b must report publisher change");
    assert_eq!(err.code(), tonic::Code::OutOfRange);

    drop(stream1_hold_tx);
    accept_task.abort();
}

#[tokio::test]
async fn draining_verified_sibling_aborts_when_primary_identity_changes_on_same_connection() {
    use std::{sync::PoisonError, task::Waker};

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let primary_is_pod_b = Arc::new(AtomicBool::new(false));
    let (stream1_hold_tx, stream1_hold_rx) = oneshot::channel::<()>();
    let (stream2_hold_tx, stream2_hold_rx) = oneshot::channel::<()>();
    let s1_hold = Arc::new(Mutex::new(Some(stream1_hold_rx)));
    let s2_hold = Arc::new(Mutex::new(Some(stream2_hold_rx)));
    let primary_is_pod_b_srv = Arc::clone(&primary_is_pod_b);
    let s1_hold_srv = Arc::clone(&s1_hold);
    let s2_hold_srv = Arc::clone(&s2_hold);

    #[expect(
        clippy::disallowed_methods,
        reason = "test server switching publisher identity on an existing primary connection"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let is_b = Arc::clone(&primary_is_pod_b_srv);
            let s1_rx = Arc::clone(&s1_hold_srv);
            let s2_rx = Arc::clone(&s2_hold_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path();
                    if conn_idx == 2 && path == "/s/SubscribeKvEvents" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream1 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-batch-1"), false);
                            h2.graceful_shutdown();
                            if let Some(hold_rx) =
                                s1_rx.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "hold draining pod-a KV stream open"
                                )]
                                tokio::spawn(async move {
                                    let _ = hold_rx.await;
                                    drop(send);
                                });
                            }
                        }
                        continue;
                    }
                    if conn_idx == 3 && path == "/s/SubscribeLoads" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream2 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-loads-1"), false);
                            h2.graceful_shutdown();
                            if let Some(hold_rx) =
                                s2_rx.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "hold second GOAWAY pod-a stream open"
                                )]
                                tokio::spawn(async move {
                                    let _ = hold_rx.await;
                                    drop(send);
                                });
                            }
                        }
                        continue;
                    }
                    let id = if conn_idx == 1 && is_b.load(Ordering::Acquire) {
                        "pod-b"
                    } else {
                        "pod-a"
                    };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects on conn 1");
    let primary1_end = primary.shared.live().expect("primary conn 1 live").end;

    // Verify conn 2 (pod-a), open KV stream 1, and observe its graceful GOAWAY.
    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("prepare isolated sibling conn 2");
    assert!(prep1.is_isolated());
    let (mut sib1_ch, _) = primary
        .kv_channel(Some(true), Some(prep1))
        .await
        .expect("select verified sibling conn 2");
    let conn2_end = sib1_ch.shared.live().expect("conn 2 live").end;
    let resp1 = call(
        &mut sib1_ch,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await
    .expect("KV stream opens on conn 2");
    let mut body1 = resp1.into_body();
    let frame1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 1 arrives")
    .expect("frame 1 present")
    .expect("frame 1 ok");
    assert_eq!(
        frame1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-1"))
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib1_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 2");

    // Reprobe parks conn 2 in PeerState::draining and verifies conn 3 (pod-a), which also GOAWAYs.
    let (mut sib2_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("loads-only reprobe verifies conn 3");
    let conn3_end = sib2_ch.shared.live().expect("conn 3 live").end;
    assert_eq!(primary.shared.peer().draining.len(), 1);
    let resp2 = call(
        &mut sib2_ch,
        request("/s/SubscribeLoads", tonic::body::Body::empty()),
    )
    .await
    .expect("loads stream opens on conn 3");
    let mut body2 = resp2.into_body();
    let loads1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect("loads frame 1 arrives")
    .expect("loads frame 1 present")
    .expect("loads frame 1 ok");
    assert_eq!(
        loads1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-loads-1"))
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib2_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 3");

    // Primary changes publisher identity to pod-b on the existing primary conn 1 (no redial).
    primary_is_pod_b.store(true, Ordering::Release);
    let (fallback_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("loads-only reprobe detects pod-b on primary and falls back on pod-a sibling");
    assert!(Arc::ptr_eq(&fallback_ch.shared, &primary.shared));
    assert!(
        Arc::ptr_eq(
            &primary.shared.live().expect("primary still live").end,
            &primary1_end
        ),
        "primary identity change occurred on the existing primary connection"
    );
    let aborted1 = tokio::time::timeout(
        Duration::from_secs(1),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("draining pod-a KV stream in PeerState::draining must abort when primary identity changes on same connection");
    assert!(
        matches!(aborted1, Some(Err(_))),
        "draining pod-a KV stream must terminate with error, got {aborted1:?}"
    );
    assert!(conn2_end.closed.load(Ordering::Acquire));

    let aborted2 = tokio::time::timeout(
        Duration::from_secs(1),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect(
        "GOAWAY pod-a sibling stream must abort when primary identity changes on same connection",
    );
    assert!(
        matches!(aborted2, Some(Err(_))),
        "GOAWAY pod-a sibling stream must terminate with error, got {aborted2:?}"
    );
    assert!(conn3_end.closed.load(Ordering::Acquire));
    {
        let g = primary.shared.peer();
        assert!(g.mode == super::SiblingMode::Shared);
        assert!(
            g.draining.is_empty(),
            "PeerState::draining must be empty after primary identity change"
        );
    }

    let err = primary
        .prepare_sibling()
        .await
        .expect_err("prepare_sibling must still report OutOfRange after loads-only reprobe");
    assert_eq!(err.code(), tonic::Code::OutOfRange);

    drop((stream1_hold_tx, stream2_hold_tx));
    accept_task.abort();
}

#[tokio::test]
async fn stale_sibling_mismatch_while_live_slot_empty_cannot_cache_shared() {
    use std::{sync::PoisonError, task::Waker};

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (conn3_drop_tx, conn3_drop_rx) = oneshot::channel::<()>();
    let c3_drop = Arc::new(Mutex::new(Some(conn3_drop_rx)));
    let c3_drop_srv = Arc::clone(&c3_drop);

    #[expect(
        clippy::disallowed_methods,
        reason = "test server exercising delayed sibling mismatch while live slot is empty"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let c3_rx = Arc::clone(&c3_drop_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                if conn_idx == 3 {
                    let mut drop_rx = c3_rx
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .expect("conn3 drop rx");
                    loop {
                        tokio::select! {
                            _ = &mut drop_rx => break,
                            next = h2.accept() => {
                                let Some(Ok((_req, mut respond))) = next else { break; };
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(reply, true);
                            }
                        }
                    }
                    return;
                }
                let id = if conn_idx == 2 { "pod-b" } else { "pod-a" };
                while let Some(Ok((_req, mut respond))) = h2.accept().await {
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                    if conn_idx == 2 {
                        h2.graceful_shutdown();
                    }
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects to pod-a");
    let primary_end = primary.shared.live().expect("primary conn 1 live").end;
    let peer = primary_end.peer_addr.get().copied();
    let cur = primary.shared.sibling();
    let gen = primary.shared.peer().gen;

    // Probe 1 hits conn 2 (pod-b), receives a mismatching ID before conn 2 GOAWAYs, and stalls
    // before finish_sibling_probe runs.
    let mut sc1 = primary.clone();
    sc1.shared = Arc::clone(&cur);
    let (probed1, conn2_end) = sc1.probe_id().await;
    assert_eq!(
        probed1.as_ref().expect("probe 1 ok"),
        &Some(http::HeaderValue::from_static("pod-b"))
    );
    let conn2_end = conn2_end.expect("probe 1 captured conn 2 end");
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = cur.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 2");

    // Probe 2 verifies replacement conn 3 (pod-a) on the same sibling Shared, then conn 3 closes.
    let prep2 = primary
        .prepare_sibling()
        .await
        .expect("probe 2 verifies pod-a conn 3");
    assert!(prep2.is_isolated());
    let conn3_end = cur.live().expect("conn 3 live").end;
    let _ = conn3_drop_tx.send(());
    tokio::time::timeout(Duration::from_secs(5), async {
        while !conn3_end.closed.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("conn 3 closed");

    // Hold cur.dial so Probe 3 clears cur.live via take_live and pauses before conn 4 installs.
    let dial_guard = cur.dial.lock().await;
    let ch3 = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test concurrent sibling probe 3")]
    let probe3 = tokio::spawn(async move { ch3.prepare_sibling().await });
    tokio::time::timeout(Duration::from_secs(5), async {
        while !(cur.live().is_none()
            && primary.shared.peer().mode == super::SiblingMode::Unverified)
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("verify_sibling cleared cur.live before replacement conn 4 installed");

    // Delayed pod-b mismatch and delayed error carrying conn2_end must be discarded when live is None.
    let pod_a = http::HeaderValue::from_static("pod-a");
    assert!(primary
        .shared
        .finish_sibling_probe(
            &primary_end,
            gen,
            peer,
            &cur,
            &pod_a,
            Some(&conn2_end),
            probed1,
        )
        .is_none());
    {
        let g = primary.shared.peer();
        assert!(
            g.mode == super::SiblingMode::Unverified,
            "stale mismatch carrying displaced End must not cache Shared when cur_live is None"
        );
        assert!(
            g.sibling.as_ref().is_some_and(|x| Arc::ptr_eq(x, &cur)),
            "stale mismatch must not clear active sibling slot mid-dial"
        );
    }
    assert!(primary
        .shared
        .finish_sibling_probe(
            &primary_end,
            gen,
            peer,
            &cur,
            &pod_a,
            Some(&conn2_end),
            Err(tonic::Status::unavailable("stale displaced probe")),
        )
        .is_none());
    assert!(
        primary
            .shared
            .peer()
            .sibling
            .as_ref()
            .is_some_and(|x| Arc::ptr_eq(x, &cur)),
        "stale error carrying displaced End must not clear active sibling slot mid-dial"
    );

    // Releasing cur.dial lets conn 4 complete isolation without needing a primary redial.
    drop(dial_guard);
    let prep3 = tokio::time::timeout(Duration::from_secs(5), probe3)
        .await
        .expect("probe 3 finishes")
        .expect("probe 3 joins")
        .expect("probe 3 succeeds");
    assert!(
        prep3.is_isolated(),
        "replacement pod-a conn 4 must isolate after stale pod-b mismatch is discarded"
    );
    assert!(primary.shared.peer().mode == super::SiblingMode::Verified);

    accept_task.abort();
}

#[tokio::test]
async fn concurrent_primary_probes_serialize_and_cannot_let_older_identity_abort_newer_sibling() {
    use std::sync::PoisonError;

    use tokio::sync::{oneshot, watch};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let primary_probes = Arc::new(AtomicUsize::new(0));
    let (probe1_arrived_tx, probe1_arrived_rx) = oneshot::channel::<()>();
    let (probe1_release_tx, probe1_release_rx) = oneshot::channel::<()>();
    let (probe2_arrived_tx, probe2_arrived_rx) = oneshot::channel::<()>();
    let (hold_siblings_tx, hold_siblings_rx) = watch::channel(false);
    let p1_gate = Arc::new(Mutex::new(Some((probe1_arrived_tx, probe1_release_rx))));
    let p2_tx = Arc::new(Mutex::new(Some(probe2_arrived_tx)));

    let probes_srv = Arc::clone(&primary_probes);
    let p1_gate_srv = Arc::clone(&p1_gate);
    let p2_tx_srv = Arc::clone(&p2_tx);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server for concurrent primary probes on unprobed primary"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let probes = Arc::clone(&probes_srv);
            let p1 = Arc::clone(&p1_gate_srv);
            let p2 = Arc::clone(&p2_tx_srv);
            let mut hold = hold_siblings_rx.clone();
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path();
                    if conn_idx == 1 && path == "/grpc.health.v1.Health/Check" {
                        let n = probes.fetch_add(1, Ordering::AcqRel) + 1;
                        if n == 1 {
                            if let Some((arrived_tx, release_rx)) =
                                p1.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                let _ = arrived_tx.send(());
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "hold first primary probe until released"
                                )]
                                tokio::spawn(async move {
                                    let _ = release_rx.await;
                                    let reply = http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                                        .header("grpc-status", "0")
                                        .body(())
                                        .expect("response");
                                    let _ = respond.send_response(reply, true);
                                });
                                continue;
                            }
                        }
                        if n == 2 {
                            if let Some(tx) =
                                p2.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                let _ = tx.send(());
                            }
                        }
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header(super::INSTANCE_ID_METADATA_KEY, "pod-b")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("response");
                        let _ = respond.send_response(reply, true);
                        continue;
                    }
                    if conn_idx == 1 {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("response");
                        let _ = respond.send_response(reply, true);
                        continue;
                    }
                    let seen = probes.load(Ordering::Acquire);
                    let released = hold.wait_for(|held| !*held);
                    let _ = tokio::time::timeout(Duration::from_secs(5), released).await;
                    let id = if seen < 2 || (conn_idx == 3 && seen == 2) {
                        "pod-a"
                    } else {
                        "pod-b"
                    };
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects unprobed on conn 1");
    assert!(primary.shared.peer().id == super::PeerId::Unprobed);

    let ch_a = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test loads-only primary probe")]
    let task_a = tokio::spawn(async move { ch_a.kv_channel(Some(false), None).await });
    tokio::time::timeout(Duration::from_secs(5), probe1_arrived_rx)
        .await
        .expect("probe 1 arrives")
        .expect("probe 1 signal");

    let ch_b = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test concurrent prepare probe")]
    let task_b = tokio::spawn(async move { ch_b.prepare_sibling().await });
    let probe2_overlapped = tokio::time::timeout(Duration::from_millis(150), probe2_arrived_rx)
        .await
        .is_ok();
    let pod_b_sib_end = if probe2_overlapped {
        let _ = tokio::time::timeout(Duration::from_secs(2), async {
            while primary.shared.peer().mode != super::SiblingMode::Verified {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        primary
            .shared
            .peer()
            .sibling
            .as_ref()
            .and_then(|s| s.live())
            .map(|c| c.end)
    } else {
        None
    };

    // When the probes serialize, hold the first caller's sibling reply until the second commits.
    let _ = hold_siblings_tx.send(!probe2_overlapped);
    let _ = probe1_release_tx.send(());
    if !probe2_overlapped {
        let pod_b = super::PeerId::Known(http::HeaderValue::from_static("pod-b"));
        tokio::time::timeout(Duration::from_secs(5), async {
            while primary.shared.peer().id != pod_b {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the second caller commits pod-b while the first sibling reply is held");
        let _ = hold_siblings_tx.send(false);
    }
    let (res_a, res_b) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(task_a, task_b)
    })
    .await
    .expect("both tasks finish");
    let res_a = res_a.expect("task_a joins");
    let res_b = res_b.expect("task_b joins");

    if let Some(end) = pod_b_sib_end {
        assert!(
            !end.closed.load(Ordering::Acquire),
            "older pod-a primary probe must not abort newer pod-b verified sibling"
        );
    }
    assert!(
        primary.shared.peer().id == super::PeerId::Known(http::HeaderValue::from_static("pod-b")),
        "older pod-a primary probe must not overwrite newer pod-b identity"
    );
    assert!(
        res_a.is_err(),
        "loads-only caller with older pod-a probe must not verify pod-a over newer pod-b"
    );
    assert!(
        !probe2_overlapped,
        "concurrent primary probes on the same connection must serialize through identity commit"
    );
    assert_eq!(
        res_b
            .expect_err("newer pod-b probe after pod-a commit must report OutOfRange")
            .code(),
        tonic::Code::OutOfRange
    );

    let prep = primary
        .prepare_sibling()
        .await
        .expect("subsequent prepare verifies pod-b sibling");
    assert!(prep.is_isolated());
    {
        let g = primary.shared.peer();
        assert!(g.mode == super::SiblingMode::Verified);
        assert!(g.id == super::PeerId::Known(http::HeaderValue::from_static("pod-b")));
    }

    accept_task.abort();
}

async fn assert_transient_primary_health_fault_preserves_draining_siblings(faults: &[u8]) {
    use std::{
        sync::{atomic::AtomicU8, PoisonError},
        task::Waker,
    };

    use tokio::sync::oneshot;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let primary_fault = Arc::new(AtomicU8::new(0));
    let (s1_next_tx, s1_next_rx) = oneshot::channel::<()>();
    let (s1_hold_tx, s1_hold_rx) = oneshot::channel::<()>();
    let (s2_next_tx, s2_next_rx) = oneshot::channel::<()>();
    let (s2_hold_tx, s2_hold_rx) = oneshot::channel::<()>();
    let s1_gates = Arc::new(Mutex::new(Some((s1_next_rx, s1_hold_rx))));
    let s2_gates = Arc::new(Mutex::new(Some((s2_next_rx, s2_hold_rx))));

    let fault_srv = Arc::clone(&primary_fault);
    let s1_srv = Arc::clone(&s1_gates);
    let s2_srv = Arc::clone(&s2_gates);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server injecting transient primary health failures after sibling GOAWAY"
    )]
    let accept_task = tokio::spawn(async move {
        let mut idx = 0usize;
        while let Ok((io, _)) = listener.accept().await {
            idx += 1;
            let conn_idx = idx;
            let fault = Arc::clone(&fault_srv);
            let s1 = Arc::clone(&s1_srv);
            let s2 = Arc::clone(&s2_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let path = req.uri().path();
                    if conn_idx == 2 && path == "/s/SubscribeKvEvents" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream1 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-batch-1"), false);
                            h2.graceful_shutdown();
                            if let Some((next_rx, hold_rx)) =
                                s1.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "hold draining conn 2 KV stream open"
                                )]
                                tokio::spawn(async move {
                                    if next_rx.await.is_ok() {
                                        let _ = send
                                            .send_data(Bytes::from_static(b"pod-a-batch-2"), false);
                                    }
                                    let _ = hold_rx.await;
                                    drop(send);
                                });
                            }
                        }
                        continue;
                    }
                    if conn_idx == 3 && path == "/s/SubscribeLoads" {
                        let reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("stream2 headers");
                        if let Ok(mut send) = respond.send_response(reply, false) {
                            let _ = send.send_data(Bytes::from_static(b"pod-a-loads-1"), false);
                            h2.graceful_shutdown();
                            if let Some((next_rx, hold_rx)) =
                                s2.lock().unwrap_or_else(PoisonError::into_inner).take()
                            {
                                #[expect(
                                    clippy::disallowed_methods,
                                    reason = "hold draining conn 3 loads stream open"
                                )]
                                tokio::spawn(async move {
                                    if next_rx.await.is_ok() {
                                        let _ = send
                                            .send_data(Bytes::from_static(b"pod-a-loads-2"), false);
                                    }
                                    let _ = hold_rx.await;
                                    drop(send);
                                });
                            }
                        }
                        continue;
                    }
                    if conn_idx == 1 && path == "/grpc.health.v1.Health/Check" {
                        match fault.load(Ordering::Acquire) {
                            1 => {
                                let reply = http::Response::builder()
                                    .status(503)
                                    .body(())
                                    .expect("503 response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            2 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "14")
                                    .body(())
                                    .expect("unavailable response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            3 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .body(())
                                    .expect("headers response");
                                if let Ok(mut send) = respond.send_response(reply, false) {
                                    let mut trailers = http::HeaderMap::new();
                                    trailers.insert(
                                        "grpc-status",
                                        http::HeaderValue::from_static("14"),
                                    );
                                    let _ = send.send_trailers(trailers);
                                }
                                continue;
                            }
                            4 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "4")
                                    .body(())
                                    .expect("deadline response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            5 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "13")
                                    .body(())
                                    .expect("internal response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            6 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "8")
                                    .body(())
                                    .expect("exhausted response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            7 => {
                                let reply = http::Response::builder()
                                    .status(404)
                                    .header("grpc-status", "14")
                                    .body(())
                                    .expect("404 response with a status header");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            8 => {
                                let reply = http::Response::builder()
                                    .status(404)
                                    .body(())
                                    .expect("404 response head");
                                if let Ok(mut send) = respond.send_response(reply, false) {
                                    let mut trailers = http::HeaderMap::new();
                                    trailers.insert(
                                        "grpc-status",
                                        http::HeaderValue::from_static("14"),
                                    );
                                    let _ = send.send_trailers(trailers);
                                }
                                continue;
                            }
                            9 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "9")
                                    .body(())
                                    .expect("failed precondition response");
                                let _ = respond.send_response(reply, true);
                                continue;
                            }
                            _ => {}
                        }
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("response");
                    let _ = respond.send_response(reply, true);
                }
                let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let mut primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", tonic::body::Body::empty()))
        .await
        .expect("primary connects on conn 1");

    let prep1 = primary
        .prepare_sibling()
        .await
        .expect("prepare isolated sibling conn 2");
    assert!(prep1.is_isolated());
    let (mut sib1_ch, _) = primary
        .kv_channel(Some(true), Some(prep1))
        .await
        .expect("select verified sibling conn 2");
    let conn2_end = sib1_ch.shared.live().expect("conn 2 live").end;
    let resp1 = call(
        &mut sib1_ch,
        request("/s/SubscribeKvEvents", tonic::body::Body::empty()),
    )
    .await
    .expect("KV stream opens on conn 2");
    let mut body1 = resp1.into_body();
    let frame1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("frame 1 arrives")
    .expect("frame 1 present")
    .expect("frame 1 ok");
    assert_eq!(
        frame1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-1"))
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib1_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 2");

    let (mut sib2_ch, _) = primary
        .kv_channel(Some(false), None)
        .await
        .expect("loads-only reprobe parks conn 2 in draining and verifies conn 3");
    let conn3_end = sib2_ch.shared.live().expect("conn 3 live").end;
    assert_eq!(primary.shared.peer().draining.len(), 1);
    let resp2 = call(
        &mut sib2_ch,
        request("/s/SubscribeLoads", tonic::body::Body::empty()),
    )
    .await
    .expect("loads stream opens on conn 3");
    let mut body2 = resp2.into_body();
    let loads1 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect("loads frame 1 arrives")
    .expect("loads frame 1 present")
    .expect("loads frame 1 ok");
    assert_eq!(
        loads1.data_ref(),
        Some(&Bytes::from_static(b"pod-a-loads-1"))
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let dead = sib2_ch.shared.live().is_some_and(|mut c| {
                let mut cx = Context::from_waker(Waker::noop());
                matches!(c.requests.poll_ready(&mut cx), Poll::Ready(Err(_)))
            });
            if dead {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("client observed GOAWAY on conn 3");

    let gen_before = primary.shared.peer().gen;
    for &fault_mode in faults {
        primary_fault.store(fault_mode, Ordering::Release);
        for ev_sub in [Some(false), Some(true)] {
            let err = primary.kv_channel(ev_sub, None).await.err().expect(
                "transient primary health failure must propagate Err instead of PeerId::Missing",
            );
            assert_eq!(err.code(), tonic::Code::Unavailable, "fault {fault_mode}");
        }
        let prep_err = primary
            .prepare_sibling()
            .await
            .expect_err("transient primary health failure must propagate Err from prepare_sibling");
        assert_eq!(prep_err.code(), tonic::Code::Unavailable);
        {
            let g = primary.shared.peer();
            assert!(
                g.id == super::PeerId::Known(http::HeaderValue::from_static("pod-a")),
                "transient fault {fault_mode} must not overwrite known primary identity"
            );
            assert_eq!(g.gen, gen_before);
            assert_eq!(
                g.moved, 0,
                "transient fault {fault_mode} must not arm resync"
            );
            assert_eq!(g.draining.len(), 1);
            assert!(g.mode == super::SiblingMode::Verified);
        }
        assert!(
            !conn2_end.closed.load(Ordering::Acquire),
            "transient fault {fault_mode} must not abort draining conn 2"
        );
        assert!(
            !conn3_end.closed.load(Ordering::Acquire),
            "transient fault {fault_mode} must not abort GOAWAY conn 3"
        );
    }

    primary_fault.store(0, Ordering::Release);
    let recovered = primary
        .prepare_sibling()
        .await
        .expect("healthy primary after transient fault must isolate without false OutOfRange");
    assert!(recovered.is_isolated());

    let _ = s1_next_tx.send(());
    let frame2 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body1).poll_frame(cx)),
    )
    .await
    .expect("draining conn 2 frame 2 arrives")
    .expect("frame 2 present")
    .expect("frame 2 ok");
    assert_eq!(
        frame2.data_ref(),
        Some(&Bytes::from_static(b"pod-a-batch-2"))
    );

    let _ = s2_next_tx.send(());
    let loads2 = tokio::time::timeout(
        Duration::from_secs(5),
        poll_fn(|cx| Pin::new(&mut body2).poll_frame(cx)),
    )
    .await
    .expect("draining conn 3 frame 2 arrives")
    .expect("loads frame 2 present")
    .expect("loads frame 2 ok");
    assert_eq!(
        loads2.data_ref(),
        Some(&Bytes::from_static(b"pod-a-loads-2"))
    );

    drop((s1_hold_tx, s2_hold_tx));
    accept_task.abort();
}

#[tokio::test]
async fn transient_primary_http_503_preserves_draining_siblings_and_identity() {
    assert_transient_primary_health_fault_preserves_draining_siblings(&[1]).await;
}

#[tokio::test]
async fn transient_primary_grpc_unavailable_preserves_draining_siblings_and_identity() {
    assert_transient_primary_health_fault_preserves_draining_siblings(&[2, 3, 4, 5, 6]).await;
}

#[tokio::test]
async fn primary_probe_failed_precondition_reaches_every_caller_as_unavailable() {
    assert_transient_primary_health_fault_preserves_draining_siblings(&[9]).await;
}

#[tokio::test]
async fn http_404_carrying_grpc_status_preserves_draining_siblings_and_identity() {
    assert_transient_primary_health_fault_preserves_draining_siblings(&[7, 8]).await;
}

#[tokio::test]
async fn idless_ok_unimplemented_and_refused_health_probe_preserve_shared_fallback() {
    for mode in [0u8, 1, 2, 3] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server for ID-less OK, UNIMPLEMENTED and refused health fallback"
        )]
        let accept_task = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
                tokio::spawn(async move {
                    let Ok(mut h2) = h2::server::handshake(io).await else {
                        return;
                    };
                    while let Some(Ok((_req, mut respond))) = h2.accept().await {
                        match mode {
                            0 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "0")
                                    .body(())
                                    .expect("ok trailers-only");
                                let _ = respond.send_response(reply, true);
                            }
                            1 => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .body(())
                                    .expect("ok unary headers");
                                if let Ok(mut send) = respond.send_response(reply, false) {
                                    let _ =
                                        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false);
                                    let mut trailers = http::HeaderMap::new();
                                    trailers
                                        .insert("grpc-status", http::HeaderValue::from_static("0"));
                                    let _ = send.send_trailers(trailers);
                                }
                            }
                            _ => {
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", if mode == 2 { "12" } else { "7" })
                                    .body(())
                                    .expect("unimplemented or refused");
                                let _ = respond.send_response(reply, true);
                            }
                        }
                    }
                });
            }
        });

        let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
        let primary =
            Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
                .expect("channel");
        let prep = primary
            .prepare_sibling()
            .await
            .expect("an ID-less, unimplemented or refused probe must fall back to shared primary");
        assert!(
            !prep.is_isolated(),
            "mode {mode} must stay on shared primary"
        );
        assert!(
            !prep.use_sibling(),
            "mode {mode} must stay on shared primary"
        );
        {
            let g = primary.shared.peer();
            assert!(g.mode == super::SiblingMode::Shared);
            assert!(g.id == super::PeerId::Missing);
        }
        accept_task.abort();
    }
}

#[tokio::test]
async fn identity_probe_sends_te_trailers_required_by_strict_grpc_servers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let probes = Arc::new(AtomicUsize::new(0));
    let resets = Arc::new(AtomicUsize::new(0));
    let probes_srv = Arc::clone(&probes);
    let resets_srv = Arc::clone(&resets);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server enforcing gRPC te: trailers on identity probes"
    )]
    let accept_task = tokio::spawn(async move {
        while let Ok((io, _)) = listener.accept().await {
            let probes = Arc::clone(&probes_srv);
            let resets = Arc::clone(&resets_srv);
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let has_te_trailers = req
                        .headers()
                        .get(http::header::TE)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v.eq_ignore_ascii_case("trailers"));
                    if !has_te_trailers {
                        resets.fetch_add(1, Ordering::SeqCst);
                        respond.send_reset(h2::Reason::INTERNAL_ERROR);
                        continue;
                    }
                    probes.fetch_add(1, Ordering::SeqCst);
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::INSTANCE_ID_METADATA_KEY, "pod-a")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("ok probe response");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
    let primary =
        Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    let prep = primary
        .prepare_sibling()
        .await
        .expect("identity probe must send te: trailers for strict gRPC servers");
    assert!(prep.is_isolated());
    assert!(prep.use_sibling());
    assert_eq!(resets.load(Ordering::SeqCst), 0);
    assert_eq!(probes.load(Ordering::SeqCst), 2);
    assert!(primary.shared.peer().mode == super::SiblingMode::Verified);
    accept_task.abort();
}

#[tokio::test]
async fn bare_http_404_and_403_health_probe_preserve_shared_fallback() {
    for (status, body_len) in [(404u16, 0usize), (404, 18), (404, 70_000), (403, 0)] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server answering HTTP 404 or 403 for identity health probes"
        )]
        let accept_task = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
                tokio::spawn(async move {
                    let Ok(mut h2) = h2::server::handshake(io).await else {
                        return;
                    };
                    while let Some(Ok((_req, mut respond))) = h2.accept().await {
                        let reply = http::Response::builder()
                            .status(status)
                            .header("content-type", "text/plain")
                            .body(())
                            .expect("error response");
                        if body_len > 0 {
                            if let Ok(mut send) = respond.send_response(reply, false) {
                                let _ = send.send_data(Bytes::from(vec![b'x'; body_len]), true);
                            }
                        } else {
                            let _ = respond.send_response(reply, true);
                        }
                    }
                });
            }
        });

        let dial = EngineDial::default().with_transport_hook(Some(Arc::new(|_| {})));
        let primary =
            Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
                .expect("channel");
        let prep = primary
            .prepare_sibling()
            .await
            .expect("a bare HTTP 404 or 403 on the health probe must fall back to shared primary");
        assert!(
            !prep.is_isolated(),
            "HTTP {status} with a {body_len}-byte body must stay on shared primary"
        );
        assert!(
            !prep.use_sibling(),
            "HTTP {status} with a {body_len}-byte body must stay on shared primary"
        );
        {
            let g = primary.shared.peer();
            assert!(g.mode == super::SiblingMode::Shared);
            assert!(g.id == super::PeerId::Missing);
        }
        accept_task.abort();
    }
}

struct StalledWriteIo {
    dropped: Arc<AtomicBool>,
}

impl Drop for StalledWriteIo {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl tokio::io::AsyncRead for StalledWriteIo {
    fn poll_read(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        _buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Poll::Pending
    }
}

impl tokio::io::AsyncWrite for StalledWriteIo {
    fn poll_write(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        _buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Poll::Pending
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Pending
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct GatedWriteIo {
    inner: DuplexStream,
    writable: Arc<AtomicBool>,
    writes: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
}

impl Drop for GatedWriteIo {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl tokio::io::AsyncRead for GatedWriteIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl tokio::io::AsyncWrite for GatedWriteIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        if !self.writable.load(Ordering::Acquire) {
            return Poll::Pending;
        }
        self.writes.fetch_add(1, Ordering::SeqCst);
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if !self.writable.load(Ordering::Acquire) {
            return Poll::Pending;
        }
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[tokio::test(start_paused = true)]
async fn stalled_preface_write_times_out_and_drops_socket_without_waiters() {
    let connect_timeout = Duration::from_millis(300);
    let prior_phase = Duration::from_millis(200);
    let remaining = connect_timeout - prior_phase;
    for verify_peer in [false, true] {
        let dropped = Arc::new(AtomicBool::new(false));
        let io = StalledWriteIo {
            dropped: Arc::clone(&dropped),
        };
        let dial_deadline = crate::RequestDeadline::after(connect_timeout);
        tokio::time::advance(prior_phase).await;
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only detached connect_io task with zero waiters"
        )]
        let task = tokio::spawn(super::connection::connect_io(
            io,
            "127.0.0.1:1".into(),
            dial_deadline,
            verify_peer,
            None,
        ));
        tokio::task::yield_now().await;
        assert!(!task.is_finished(), "verify_peer={verify_peer}");
        assert!(
            !dropped.load(Ordering::Acquire),
            "verify_peer={verify_peer}"
        );

        tokio::time::advance(remaining - Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(!task.is_finished(), "verify_peer={verify_peer}");
        assert!(
            !dropped.load(Ordering::Acquire),
            "verify_peer={verify_peer}"
        );

        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert!(task.is_finished(), "verify_peer={verify_peer}");
        assert!(dropped.load(Ordering::Acquire), "verify_peer={verify_peer}");

        let err = task
            .await
            .expect("detached task finished")
            .expect_err("stalled HTTP/2 preface must time out");
        let status = tonic::Status::from_error(tonic::ConnectError(err).into());
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
        assert_eq!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::TimedOut),
            "{status:?}"
        );
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms"),
            "{status:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn preface_write_becoming_ready_at_or_after_deadline_still_times_out() {
    let connect_timeout = Duration::from_millis(300);
    for (label, advance_by) in [
        ("at-deadline", connect_timeout),
        ("past-deadline", connect_timeout + Duration::from_millis(10)),
    ] {
        let (client_io, mut server_io) = tokio::io::duplex(64 * 1024);
        let writable = Arc::new(AtomicBool::new(false));
        let writes = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let io = GatedWriteIo {
            inner: client_io,
            writable: Arc::clone(&writable),
            writes: Arc::clone(&writes),
            dropped: Arc::clone(&dropped),
        };
        let dial_deadline = crate::RequestDeadline::after(connect_timeout);
        let mut fut = Box::pin(super::connection::connect_io(
            io,
            "127.0.0.1:1".into(),
            dial_deadline,
            false,
            None,
        ));
        assert!(futures::poll!(&mut fut).is_pending(), "{label}");
        assert!(!dropped.load(Ordering::Acquire), "{label}");

        tokio::time::advance(advance_by).await;
        writable.store(true, Ordering::Release);

        let err = fut
            .await
            .expect_err("write becoming ready at or after deadline must still time out");
        let status = tonic::Status::from_error(tonic::ConnectError(err).into());
        assert_eq!(
            status.code(),
            tonic::Code::Unavailable,
            "{label}: {status:?}"
        );
        assert_eq!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::TimedOut),
            "{label}: {status:?}"
        );
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms"),
            "{label}: {status:?}"
        );
        assert!(dropped.load(Ordering::Acquire), "{label}");
        assert_eq!(writes.load(Ordering::SeqCst), 0, "{label}");

        let mut buf = [0u8; 32];
        assert_eq!(
            server_io.read(&mut buf).await.expect("peer sees clean EOF"),
            0,
            "{label}"
        );
    }

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let writable = Arc::new(AtomicBool::new(false));
    let writes = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let io = GatedWriteIo {
        inner: client_io,
        writable: Arc::clone(&writable),
        writes: Arc::clone(&writes),
        dropped: Arc::clone(&dropped),
    };
    let dial_deadline = crate::RequestDeadline::after(connect_timeout);
    let mut fut = Box::pin(super::connection::connect_io(
        io,
        "127.0.0.1:1".into(),
        dial_deadline,
        false,
        None,
    ));
    assert!(futures::poll!(&mut fut).is_pending());
    tokio::time::advance(connect_timeout - Duration::from_millis(1)).await;
    writable.store(true, Ordering::Release);
    let conn = fut
        .await
        .expect("write becoming ready before deadline succeeds");
    assert!(writes.load(Ordering::SeqCst) > 0);
    drop(conn);
    drop(server_io);
}

#[tokio::test(start_paused = true)]
async fn connect_addrs_divides_remaining_budget_after_startup_delay() {
    let connect_timeout = Duration::from_millis(300);
    let dial_deadline = crate::RequestDeadline::after(connect_timeout);
    tokio::time::advance(Duration::from_millis(200)).await;

    let addr1: std::net::SocketAddr = "127.0.0.1:1".parse().expect("addr1");
    let addr2: std::net::SocketAddr = "127.0.0.1:2".parse().expect("addr2");
    let started = tokio::time::Instant::now();
    let attempts = Arc::new(Mutex::new(Vec::new()));

    let res = tokio::time::timeout_at(
        dial_deadline.at(),
        super::connection::connect_addrs("dual.invalid", vec![addr1, addr2], dial_deadline, {
            let attempts = Arc::clone(&attempts);
            move |addr| {
                attempts.lock().unwrap().push((addr, started.elapsed()));
                async move {
                    if addr == addr1 {
                        std::future::pending::<io::Result<std::net::SocketAddr>>().await
                    } else {
                        Ok(addr)
                    }
                }
            }
        }),
    )
    .await
    .expect("outer deadline must not preempt healthy second address")
    .expect("second address succeeds within remaining half-budget");
    assert_eq!(res, addr2);
    assert_eq!(
        *attempts.lock().unwrap(),
        vec![(addr1, Duration::ZERO), (addr2, Duration::from_millis(50))]
    );

    let dial_deadline2 = crate::RequestDeadline::after(connect_timeout);
    tokio::time::advance(Duration::from_millis(200)).await;
    let res2 = tokio::time::timeout_at(
        dial_deadline2.at(),
        super::connection::connect_addrs(
            "dual.invalid",
            vec![addr1, addr2],
            dial_deadline2,
            move |addr| async move {
                if addr == addr1 {
                    Err(io::Error::new(io::ErrorKind::ConnectionRefused, "refused"))
                } else {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    Ok(addr)
                }
            },
        ),
    )
    .await
    .expect("fast refusal leaves full remaining budget for second address")
    .expect("second address connects within remaining 100ms");
    assert_eq!(res2, addr2);
}

#[tokio::test(start_paused = true)]
async fn connect_addrs_expired_deadline_never_polls_second_address_or_masks_timeout() {
    let connect_timeout = Duration::from_millis(300);
    let dial_deadline = crate::RequestDeadline::after(connect_timeout);
    tokio::time::advance(Duration::from_millis(200)).await;

    let addr1: std::net::SocketAddr = "127.0.0.1:1".parse().expect("addr1");
    let addr2: std::net::SocketAddr = "127.0.0.1:2".parse().expect("addr2");
    let attempts = Arc::new(Mutex::new(Vec::new()));

    let mut fut = Box::pin(super::connection::connect_addrs(
        "dual.invalid",
        vec![addr1, addr2],
        dial_deadline,
        {
            let attempts = Arc::clone(&attempts);
            move |addr| {
                attempts.lock().unwrap().push(addr);
                async move {
                    if addr == addr1 {
                        std::future::pending::<io::Result<std::net::SocketAddr>>().await
                    } else {
                        Err(io::Error::new(io::ErrorKind::ConnectionRefused, "refused"))
                    }
                }
            }
        },
    ));
    assert!(futures::poll!(&mut fut).is_pending());

    tokio::time::advance(Duration::from_millis(110)).await;
    let err = fut
        .await
        .expect_err("expired dial must return timeout instead of polling second address");
    assert_eq!(err.kind(), io::ErrorKind::TimedOut);
    assert_eq!(*attempts.lock().unwrap(), vec![addr1]);
    let msg = err.to_string();
    assert!(msg.contains(&addr1.to_string()), "{msg}");
    assert!(!msg.contains(&addr2.to_string()), "{msg}");
    let status = tonic::Status::from_error(tonic::ConnectError(err.into()).into());
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 300ms")
    );

    let already_expired_attempts = Arc::new(Mutex::new(Vec::new()));
    let err2 =
        super::connection::connect_addrs("dual.invalid", vec![addr1, addr2], dial_deadline, {
            let attempts = Arc::clone(&already_expired_attempts);
            move |addr| {
                attempts.lock().unwrap().push(addr);
                std::future::ready(Err::<std::net::SocketAddr, _>(io::Error::new(
                    io::ErrorKind::ConnectionRefused,
                    "refused",
                )))
            }
        })
        .await
        .expect_err("already-expired deadline must fail before first address");
    assert_eq!(err2.kind(), io::ErrorKind::TimedOut);
    assert!(already_expired_attempts.lock().unwrap().is_empty());
    let msg2 = err2.to_string();
    assert!(msg2.contains("dual.invalid"), "{msg2}");
    assert!(!msg2.contains(&addr1.to_string()), "{msg2}");
    assert!(!msg2.contains(&addr2.to_string()), "{msg2}");
}

#[cfg(feature = "test-util")]
#[tokio::test(start_paused = true)]
async fn expired_test_util_dial_never_invokes_one_shot_connector() {
    let connect_timeout = Duration::from_millis(300);
    let exact_deadline = crate::RequestDeadline::after(connect_timeout);
    tokio::time::advance(connect_timeout).await;
    assert_eq!(tokio::time::Instant::now(), exact_deadline.at());

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only one-shot peer")]
    let peer_task = tokio::spawn(serve_grpc_ok(server_io, |_| {}));
    let one_shot = Arc::new(Mutex::new(Some(client_io)));
    let invocations = Arc::new(AtomicUsize::new(0));
    let connector = {
        let one_shot = Arc::clone(&one_shot);
        let invocations = Arc::clone(&invocations);
        move || {
            invocations.fetch_add(1, Ordering::SeqCst);
            let io = one_shot.lock().unwrap().take();
            std::future::ready(
                io.ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "stream consumed")),
            )
        }
    };

    for label in ["at-deadline", "past-deadline"] {
        if label == "past-deadline" {
            tokio::time::advance(Duration::from_millis(10)).await;
            assert!(tokio::time::Instant::now() > exact_deadline.at());
        }
        let err =
            super::connection::connect_with(&connector, "in-memory.invalid", exact_deadline, None)
                .await
                .expect_err(label);
        let status = tonic::Status::from_error(tonic::ConnectError(err).into());
        assert_eq!(status.code(), tonic::Code::Unavailable, "{label}");
        assert_eq!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::TimedOut),
            "{label}"
        );
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms"),
            "{label}"
        );
        assert_eq!(invocations.load(Ordering::SeqCst), 0, "{label}");
    }

    let fresh_deadline = crate::RequestDeadline::after(connect_timeout);
    let mut conn =
        super::connection::connect_with(&connector, "in-memory.invalid", fresh_deadline, None)
            .await
            .expect("fresh deadline invokes preserved one-shot stream");
    poll_fn(|cx| conn.requests.poll_ready(cx))
        .await
        .expect("connected stream is ready");
    assert_eq!(invocations.load(Ordering::SeqCst), 1);
    drop(conn);
    peer_task.abort();
}

#[cfg(feature = "test-util")]
#[tokio::test(start_paused = true)]
async fn channel_dial_shares_one_deadline_across_connector_and_handshake() {
    let started = tokio::time::Instant::now();
    let connector_delay = Duration::from_secs(6);
    assert!(connector_delay < DEFAULT_CONNECT_TIMEOUT);

    let dropped = Arc::new(AtomicBool::new(false));
    let err = Channel::connect_with_connector({
        let dropped = Arc::clone(&dropped);
        move || {
            let io = StalledWriteIo {
                dropped: Arc::clone(&dropped),
            };
            async move {
                tokio::time::sleep(connector_delay).await;
                Ok::<_, io::Error>(io)
            }
        }
    })
    .await
    .err()
    .expect("stalled preface must time out at the shared dial deadline");
    assert_eq!(
        started.elapsed(),
        DEFAULT_CONNECT_TIMEOUT,
        "handshake must share the deadline with the connector phase: {err}"
    );
    assert!(dropped.load(Ordering::Acquire));

    let status = tonic::Status::from_error(tonic::ConnectError(err).into());
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::TimedOut),
        "{status:?}"
    );
    let expected = format!("no connection within {DEFAULT_CONNECT_TIMEOUT:?}");
    assert_eq!(
        dial_failure_without_peer(&status),
        Some(expected.as_str()),
        "{status:?}"
    );
}

#[tokio::test]
async fn primary_redial_after_kv_channel_carries_publisher_incarnation_to_new_peer() {
    use std::net::SocketAddr;

    use prost::Message as _;
    use tokio::sync::{mpsc, oneshot};

    use super::connection::test_hosts::HostOverride;
    use crate::{
        common_proto::{KvEventBatch, SubscribeKvEventsRequest},
        vllm_proto::vllm_engine_client::VllmEngineClient,
    };

    type SeenSubs = Arc<Mutex<Vec<(u64, u64)>>>;

    async fn spawn_peer(incarnation: u64) -> (SocketAddr, SeenSubs, mpsc::UnboundedSender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let seen: SeenSubs = Arc::new(Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen);
        let (drop_tx, mut drop_rx) = mpsc::unbounded_channel();
        #[expect(
            clippy::disallowed_methods,
            reason = "test peer for post-kv_channel redial"
        )]
        tokio::spawn(async move {
            let mut conn_idx = 0usize;
            while let Ok((io, _)) = listener.accept().await {
                conn_idx += 1;
                let seen_conn = Arc::clone(&seen_srv);
                let mut kill_rx = if conn_idx == 1 {
                    let (kill_tx, kill_rx) = oneshot::channel();
                    let mut rx = std::mem::replace(&mut drop_rx, mpsc::unbounded_channel().1);
                    #[expect(clippy::disallowed_methods, reason = "test primary cut trigger")]
                    tokio::spawn(async move {
                        let _ = rx.recv().await;
                        let _ = kill_tx.send(());
                    });
                    Some(kill_rx)
                } else {
                    None
                };
                #[expect(clippy::disallowed_methods, reason = "test h2 connection handler")]
                tokio::spawn(async move {
                    let Ok(mut h2) = h2::server::handshake(io).await else {
                        return;
                    };
                    loop {
                        let kill = async {
                            match kill_rx.as_mut() {
                                Some(rx) => {
                                    let _ = rx.await;
                                }
                                None => std::future::pending::<()>().await,
                            }
                        };
                        tokio::select! {
                            () = kill => break,
                            next = h2.accept() => {
                                let Some(Ok((req, mut respond))) = next else { break };
                                let path = req.uri().path().to_owned();
                                if path == "/grpc.health.v1.Health/Check" {
                                    let reply = http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header("grpc-status", "0")
                                        .body(())
                                        .expect("health reply");
                                    let _ = respond.send_response(reply, true);
                                    continue;
                                }
                                let mut recv = req.into_body();
                                let mut raw = Vec::new();
                                while let Some(Ok(chunk)) = recv.data().await {
                                    let _ = recv.flow_control().release_capacity(chunk.len());
                                    raw.extend_from_slice(&chunk);
                                }
                                let asked = SubscribeKvEventsRequest::decode(&raw[5..])
                                    .expect("decode SubscribeKvEventsRequest");
                                seen_conn
                                    .lock()
                                    .expect("seen")
                                    .push((asked.start_sequence_number, asked.publisher_incarnation));
                                if asked.publisher_incarnation != 0
                                    && asked.publisher_incarnation != incarnation
                                {
                                    let reply = http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header("grpc-status", "11")
                                        .header("grpc-message", "publisher incarnation mismatch")
                                        .body(())
                                        .expect("out-of-range reply");
                                    let _ = respond.send_response(reply, true);
                                    continue;
                                }
                                let mut payload = Vec::new();
                                KvEventBatch {
                                    sequence_number: asked.start_sequence_number + 1,
                                    publisher_incarnation: incarnation,
                                    ..Default::default()
                                }
                                .encode(&mut payload)
                                .expect("encode batch");
                                let mut frame = Vec::with_capacity(5 + payload.len());
                                frame.push(0);
                                frame.extend_from_slice(
                                    &(u32::try_from(payload.len()).expect("len")).to_be_bytes(),
                                );
                                frame.extend_from_slice(&payload);
                                let reply = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .body(())
                                    .expect("stream head");
                                if let Ok(mut send) = respond.send_response(reply, false) {
                                    let _ = send.send_data(Bytes::from(frame), false);
                                    let mut trailers = http::HeaderMap::new();
                                    trailers.insert(
                                        "grpc-status",
                                        http::HeaderValue::from_static("0"),
                                    );
                                    let _ = send.send_trailers(trailers);
                                }
                            }
                        }
                    }
                });
            }
        });
        (addr, seen, drop_tx)
    }

    let (addr_a, _seen_a, drop_a) = spawn_peer(111).await;
    let (addr_b, seen_b, _drop_b) = spawn_peer(222).await;
    let dns = HostOverride::bind("kv-redial-incarnation.test", vec![addr_a]);

    let primary = Channel::unconnected(
        "grpc://kv-redial-incarnation.test:80",
        DEFAULT_CONNECT_TIMEOUT,
    )
    .expect("primary");
    let prep = primary
        .prepare_sibling()
        .await
        .expect("shared prepare on A");
    assert!(
        !prep.use_sibling(),
        "ID-less peer A must use shared primary"
    );
    let (ch, _) = primary
        .kv_channel(Some(true), Some(prep))
        .await
        .expect("kv_channel returns shared primary on A");
    let conn_a = primary.shared.live().expect("live primary on A").end;

    // Close primary on A after kv_channel returned and move DNS to peer B before dispatch.
    let _ = drop_a.send(());
    tokio::time::timeout(Duration::from_secs(5), async {
        while !conn_a.closed.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("primary connection on A closed");
    dns.set(vec![addr_b]);

    let err = VllmEngineClient::new(ch)
        .subscribe_kv_events(tonic::Request::new(SubscribeKvEventsRequest {
            start_sequence_number: 5,
            load_records_before_first_batch: true,
            loads_only: false,
            content_hashes_only: false,
            publisher_incarnation: 111,
        }))
        .await
        .expect_err("new publisher B must reject stale incarnation 111 with OutOfRange");
    assert_eq!(err.code(), tonic::Code::OutOfRange);
    assert_eq!(*seen_b.lock().expect("seen_b"), vec![(5, 111)]);
    assert_eq!(
        primary.shared.peer().moved,
        super::RESYNC_EVENTS | super::RESYNC_PREPARE
    );
}
