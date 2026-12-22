mod credentials;
#[cfg(feature = "engine-port")]
mod policy;

use std::{
    future::{poll_fn, Future},
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    task::{Context, Poll},
    time::Duration,
};

use http_body::Frame;
use smg_worker::worker::EngineDial;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream},
    net::{TcpListener, TcpStream},
    sync::{oneshot, watch},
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
    let end = Arc::new(End::on_current_runtime());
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
    }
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
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut preface = [0u8; 24];
        sock.read_exact(&mut preface).await.expect("read preface");
        assert_eq!(&preface[..16], b"PRI * HTTP/2.0\r\n");
        let (kind, _flags, _id, payload) = read_frame(&mut sock).await.expect("a frame");
        assert_eq!(kind, 0x4, "first frame must be SETTINGS");
        payload
    };
    let url = format!("http://{addr}");
    let (payload, connected) = tokio::join!(read_settings, super::connect_channel(&url));
    connected.expect("connect");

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

async fn attach_duplex(ch: &Channel, io: DuplexStream, sw: u32, cw: u32) -> Arc<End> {
    let (requests, mut driver) = open(io, sw, cw).await.expect("h2 handshake");
    let pings = driver.ping_pong().expect("pings");
    let end = Arc::new(End::on_current_runtime());
    let ended = Arc::clone(&end);
    #[expect(clippy::disallowed_methods, reason = "test-only connection driver")]
    tokio::spawn(async move {
        let _ = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
    });
    *ch.shared.live.lock().unwrap() = Some(Connection {
        requests,
        end: Arc::clone(&end),
    });
    end
}

#[tokio::test]
async fn cancelled_caller_does_not_abort_in_flight_dial() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let accepted = Arc::new(AtomicUsize::new(0));
    let (accepted_tx, accepted_rx) = oneshot::channel();

    #[expect(clippy::disallowed_methods, reason = "test-only peer")]
    tokio::spawn({
        let accepted = Arc::clone(&accepted);
        async move {
            let (io, _) = listener.accept().await.expect("accept first");
            accepted.fetch_add(1, Ordering::SeqCst);
            let _ = accepted_tx.send(());
            #[expect(clippy::disallowed_methods, reason = "test-only connection")]
            tokio::spawn(serve_grpc_ok(io, |_| {}));

            while let Ok((extra_io, _)) = listener.accept().await {
                accepted.fetch_add(1, Ordering::SeqCst);
                #[expect(clippy::disallowed_methods, reason = "test-only connection")]
                tokio::spawn(serve_grpc_ok(extra_io, |_| {}));
            }
        }
    });

    let mut ch = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = ch.shared.dial_gate.lock().await;
    let mut ch_first = ch.clone();
    let mut first = Box::pin(call(
        &mut ch_first,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    drop(first);
    drop(ch_first);

    drop(held);
    tokio::time::timeout(Duration::from_secs(5), accepted_rx)
        .await
        .expect("in-flight dial completes after caller cancellation")
        .expect("tcp accepted");

    let response = call(&mut ch, request("/health", tonic::body::Body::empty()))
        .await
        .expect("retry uses connection published by surviving dial");
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(accepted.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn connect_and_single_flight_dial_with_duration_max_timeout() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let mut direct = super::connect_channel_with_timeout(&peer.url, Duration::MAX)
        .await
        .expect("direct connect with Duration::MAX");
    let resp = call(&mut direct, request("/health", tonic::body::Body::empty()))
        .await
        .expect("direct call succeeds");
    assert_eq!(resp.status(), http::StatusCode::OK);

    let mut lazy = Channel::unconnected(&peer.url, Duration::MAX).expect("unconnected channel");
    let resp2 = call(&mut lazy, request("/health", tonic::body::Body::empty()))
        .await
        .expect("single-flight dial connects without Instant overflow");
    assert_eq!(resp2.status(), http::StatusCode::OK);
    assert_eq!(peer.connections(), 2);
    peer.stop().await;
}

#[test]
fn unpolled_cancelled_dial_task_does_not_wedge_surviving_channel() {
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");
    let peer = rt2.block_on(OkPeer::start("127.0.0.1:0"));
    let mut channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");

    let rt1 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt1");
    rt1.block_on(async {
        let rt = tokio::runtime::Handle::current().id();
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .push(Arc::new(channel.shared.spawn_dial(rt)));
    });
    drop(rt1);

    assert!(channel
        .shared
        .dial
        .lock()
        .unwrap()
        .first()
        .expect("unpolled task left finished handle")
        .task
        .is_finished());

    rt2.block_on(async {
        let resp = call(&mut channel, request("/health", tonic::body::Body::empty()))
            .await
            .expect("surviving channel discards dead dial task and connects on new runtime");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert!(channel.shared.dial.lock().unwrap().is_empty());

    rt2.block_on(peer.stop());
}

#[test]
fn parked_runtime_dial_does_not_block_other_runtime() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");
    let channel =
        Channel::unconnected(&peer.url, Duration::from_millis(500)).expect("unconnected channel");
    let mut ch1 = channel.clone();

    let rt1 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt1");
    let mut parked_rpc = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    rt1.block_on(async {
        assert!(futures::poll!(&mut parked_rpc).is_pending());
    });

    let parked_slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("parked dial occupies slot"),
    );
    assert!(!parked_slot.task.is_finished());

    let mut ch2_a = channel.clone();
    let mut ch2_b = channel.clone();
    rt2.block_on(async {
        let (resp_a, resp_b) = tokio::time::timeout(
            Duration::from_secs(5),
            futures::future::join(
                call(&mut ch2_a, request("/health", tonic::body::Body::empty())),
                call(&mut ch2_b, request("/health", tonic::body::Body::empty())),
            ),
        )
        .await
        .expect("rt2 must not hang behind parked rt1");
        assert_eq!(
            resp_a.expect("first rt2 caller connects").status(),
            http::StatusCode::OK
        );
        assert_eq!(
            resp_b
                .expect("second rt2 caller shares local dial")
                .status(),
            http::StatusCode::OK
        );
    });

    assert!(channel.shared.live().is_some());
    assert_eq!(peer.connections(), 1);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    drop(parked_rpc);
    drop(ch1);
    drop(ch2_a);
    drop(ch2_b);
    drop(channel);

    rt1.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !parked_slot.task.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("aborted parked dial task terminates when rt1 resumes");
    });
    assert_eq!(peer.connections(), 1);

    drop(parked_slot);
    drop(rt1);
    drop(rt2);
    rt_peer.block_on(peer.stop());
}

#[test]
fn migrated_rpc_rejoins_acquisition_and_uses_local_timer_on_new_runtime() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt1 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt1");
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");

    let channel =
        Channel::unconnected(&peer.url, Duration::from_millis(500)).expect("unconnected channel");
    let mut ch1 = channel.clone();
    let mut parked_rpc = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    rt1.block_on(async {
        assert!(futures::poll!(&mut parked_rpc).is_pending());
    });
    let parked_slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("parked dial occupies slot"),
    );
    assert!(!parked_slot.task.is_finished());

    rt2.block_on(async {
        let resp = tokio::time::timeout(Duration::from_secs(5), parked_rpc)
            .await
            .expect("migrated RPC must not hang behind parked rt1")
            .expect("migrated RPC connects on rt2");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert!(!parked_slot.task.is_finished());
    assert_eq!(peer.connections(), 1);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    drop(ch1);
    drop(channel);
    drop(parked_slot);

    let rt2_paused = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt2_paused");
    let connect_timeout = Duration::from_millis(200);
    let gated = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("gated channel");
    let held = rt1.block_on(Arc::clone(&gated.shared.dial_gate).lock_owned());
    let mut g_dialer = gated.clone();
    let mut g_waiter = gated.clone();
    let mut dialer = Box::pin(call(
        &mut g_dialer,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut waiter = Box::pin(call(
        &mut g_waiter,
        request("/health", tonic::body::Body::empty()),
    ));
    rt1.block_on(async {
        assert!(futures::poll!(&mut dialer).is_pending());
        assert!(futures::poll!(&mut waiter).is_pending());
    });
    assert_eq!(gated.shared.dials.load(Ordering::Acquire), 1);
    drop(dialer);
    drop(g_dialer);

    rt2_paused.block_on(async {
        let err = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("migrated waiter must not hang on parked rt1's timer")
            .expect_err("migrated waiter times out on rt2's local timer");
        let status = tonic::Status::from_error(err);
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 200ms")
        );
    });
    assert_eq!(gated.shared.dials.load(Ordering::Acquire), 2);

    drop(g_waiter);
    drop(gated);
    drop(held);
    drop(rt1);
    drop(rt2);
    drop(rt2_paused);
    rt_peer.block_on(peer.stop());
}

#[test]
fn slower_current_thread_dial_preserves_published_multi_thread_connection() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_ct = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_ct");
    let rt_mt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_mt");

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let mut ch_ct = channel.clone();
    let mut ct_rpc = Box::pin(call(
        &mut ch_ct,
        request("/health", tonic::body::Body::empty()),
    ));
    rt_ct.block_on(async {
        assert!(futures::poll!(&mut ct_rpc).is_pending());
    });
    drop(ct_rpc);
    let ct_slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("current-thread dial occupies slot 1"),
    );
    assert_eq!(ct_slot.id, 1);
    assert!(!ct_slot.task.is_finished());
    assert!(channel.shared.live().is_none());

    let mut ch_mt = channel.clone();
    rt_mt.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(5),
            call(&mut ch_mt, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("multi-thread caller completes")
        .expect("multi-thread caller connects");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    let mt_live = channel.shared.live().expect("multi-thread published live");
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert_eq!(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>(),
        vec![1],
    );

    rt_ct.block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !ct_slot.task.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("slower current-thread dial completes");
    });
    assert!(channel.shared.dial.lock().unwrap().is_empty());
    assert!(
        Arc::ptr_eq(
            &channel
                .shared
                .live()
                .expect("live connection preserved")
                .end,
            &mt_live.end,
        ),
        "slower current-thread dial must not overwrite healthy multi-thread connection",
    );

    rt_mt.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(5),
            call(&mut ch_mt, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("subsequent multi-thread RPC completes")
        .expect("subsequent multi-thread RPC reuses preserved connection");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    rt_ct.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(5),
            call(&mut ch_ct, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("current-thread RPC completes")
        .expect("current-thread RPC also reuses preserved multi-thread connection");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert!(Arc::ptr_eq(
        &channel
            .shared
            .live()
            .expect("multi-thread live still active")
            .end,
        &mt_live.end,
    ));

    drop(ct_slot);
    drop(mt_live);
    drop(ch_ct);
    drop(ch_mt);
    drop(channel);
    drop(rt_ct);
    drop(rt_mt);
    rt_peer.block_on(peer.stop());
}

#[tokio::test(start_paused = true)]
async fn expired_dial_slot_is_evicted_and_never_clobbers_replacement() {
    let connect_timeout = Duration::from_millis(300);
    let channel = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held = Arc::clone(&channel.shared.dial_gate).lock_owned().await;

    let mut ch1 = channel.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    let slot1 = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("first dial occupies slot"),
    );
    drop(first);

    tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;

    let mut ch2 = channel.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let active_ids: Vec<u64> = channel
        .shared
        .dial
        .lock()
        .unwrap()
        .iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(active_ids, vec![2]);

    let (c2_client, c2_server) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only replacement peer")]
    let c2_peer = tokio::spawn(serve_grpc_ok(c2_server, |_| {}));
    let c2_end = attach_duplex(&channel, c2_client, STREAM_WINDOW, CONNECTION_WINDOW).await;

    let slot1 = Arc::try_unwrap(slot1)
        .ok()
        .expect("evicted slot has no other owners");
    let join_err = tokio::time::timeout(Duration::from_secs(2), slot1.task)
        .await
        .expect("evicted dial task must be cancelled while gate is still held")
        .expect_err("evicted dial task must return cancelled JoinError");
    assert!(
        join_err.is_cancelled(),
        "expected cancelled JoinError, got {join_err:?}"
    );
    assert!(Arc::ptr_eq(
        &channel.shared.live().expect("replacement stays live").end,
        &c2_end,
    ));

    drop(second);
    drop(ch1);
    drop(ch2);
    drop(channel);
    drop(held);
    c2_peer.abort();
}

#[test]
fn parked_runtime_after_publication_does_not_wedge_other_runtime() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let wait_for_connections = |expected: usize, context: &str| {
        rt_peer.block_on(async {
            tokio::time::timeout(Duration::from_secs(2), async {
                while peer.connections() < expected {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect(context);
        });
    };
    let rt1 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt1");
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");

    let mut ch_after =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let mut ch_after_1 = ch_after.clone();
    rt1.block_on(async {
        let held = ch_after.shared.dial_gate.lock().await;
        let mut first = Box::pin(call(
            &mut ch_after_1,
            request("/health", tonic::body::Body::empty()),
        ));
        assert!(futures::poll!(&mut first).is_pending());
        drop(first);
        drop(held);
        tokio::time::timeout(Duration::from_secs(2), async {
            while ch_after.shared.live().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached dial publishes on rt1");
    });
    let published_on_rt1 = ch_after.shared.live().expect("rt1 published live");
    wait_for_connections(1, "peer accepts rt1 connection");
    assert_eq!(peer.connections(), 1);

    rt2.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            call(
                &mut ch_after,
                request("/health", tonic::body::Body::empty()),
            ),
        )
        .await
        .expect("rt2 must not hang on parked rt1's published connection")
        .expect("rt2 redials locally");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert_eq!(peer.connections(), 2);
    assert!(!Arc::ptr_eq(
        &published_on_rt1.end,
        &ch_after.shared.live().expect("rt2 replaced live").end,
    ));

    let ch_waiting =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let mut ch_waiting_1 = ch_waiting.clone();
    let mut ch_waiting_2 = ch_waiting.clone();
    let held = rt1.block_on(Arc::clone(&ch_waiting.shared.dial_gate).lock_owned());
    rt1.block_on(async {
        let mut first = Box::pin(call(
            &mut ch_waiting_1,
            request("/health", tonic::body::Body::empty()),
        ));
        assert!(futures::poll!(&mut first).is_pending());
        drop(first);
    });
    let mut rt2_waiter = Box::pin(call(
        &mut ch_waiting_2,
        request("/health", tonic::body::Body::empty()),
    ));
    rt2.block_on(async {
        assert!(futures::poll!(&mut rt2_waiter).is_pending());
    });
    drop(held);
    rt1.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while ch_waiting.shared.live().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached dial publishes on rt1 while rt2 waits");
    });
    wait_for_connections(3, "peer accepts rt1 connection while rt2 waits");
    assert_eq!(peer.connections(), 3);

    rt2.block_on(async {
        let resp = tokio::time::timeout(Duration::from_secs(2), rt2_waiter)
            .await
            .expect("queued rt2 waiter must not reuse parked rt1 connection")
            .expect("queued rt2 waiter redials locally");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert_eq!(peer.connections(), 4);

    drop(rt1);
    drop(rt2);
    rt_peer.block_on(peer.stop());
}

#[tokio::test(start_paused = true)]
async fn concurrent_callers_share_pre_spawn_deadline_and_bound_total_wait() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair};

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_pem = ca_params.self_signed(&ca_key).expect("ca cert").pem();
    let tls = super::GrpcTlsConfig::from_pem(&[ca_pem.into_bytes()], None)
        .expect("tls config")
        .with_sni_hostname("engine.internal")
        .expect("sni");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind silent listener");
    let addr = listener.local_addr().expect("local addr");
    let accepted = Arc::new(AtomicUsize::new(0));
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only silent TLS peer")]
    let peer = tokio::spawn({
        let accepted = Arc::clone(&accepted);
        async move {
            let mut held_sockets = Vec::new();
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    res = listener.accept() => {
                        let Ok((sock, _)) = res else { break; };
                        accepted.fetch_add(1, Ordering::SeqCst);
                        held_sockets.push(sock);
                    }
                }
            }
        }
    });

    let connect_timeout = Duration::from_millis(300);
    let channel = Channel::unconnected_with_tls(
        &format!("grpcs://{addr}"),
        connect_timeout,
        &EngineDial::default(),
        Some(tls),
    )
    .expect("grpcs channel");

    let held = channel.shared.dial_gate.lock().await;
    let started = tokio::time::Instant::now();
    let mut ch_a = channel.clone();
    let mut ch_b = channel.clone();
    let mut caller_a = Box::pin(call(
        &mut ch_a,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut caller_b = Box::pin(call(
        &mut ch_b,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller_a).is_pending());
    assert!(futures::poll!(&mut caller_b).is_pending());

    tokio::time::sleep(Duration::from_millis(75)).await;
    drop(held);

    let (res_a, res_b) = tokio::join!(caller_a, caller_b);
    let elapsed = started.elapsed();
    assert_eq!(elapsed, connect_timeout);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    assert!(accepted.load(Ordering::SeqCst) <= 1);
    for res in [res_a, res_b] {
        let status = tonic::Status::from_error(res.expect_err("connect timeout"));
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms")
        );
    }
    let _ = stop_tx.send(());
    peer.await.expect("silent peer stopped");

    let stalled = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held_forever = Arc::clone(&stalled.shared.dial_gate).lock_owned().await;
    let started_stalled = tokio::time::Instant::now();
    let mut s_a = stalled.clone();
    let mut s_b = stalled.clone();
    let (err_a, err_b) = tokio::join!(
        call(&mut s_a, request("/health", tonic::body::Body::empty())),
        call(&mut s_b, request("/health", tonic::body::Body::empty())),
    );
    assert_eq!(
        started_stalled.elapsed(),
        connect_timeout + super::DIAL_SLOT_GRACE
    );
    for res in [err_a, err_b] {
        let status = tonic::Status::from_error(res.expect_err("bounded resolution wait"));
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms")
        );
    }
    drop(stalled);
    drop(s_a);
    drop(s_b);
    drop(held_forever);
}

#[tokio::test]
async fn delayed_dial_waiter_uses_newer_live_connection_after_replacement() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let (drop_a_tx, drop_a_rx) = oneshot::channel::<()>();
    let (stop_b_tx, stop_b_rx) = oneshot::channel::<()>();
    let b_requests = Arc::new(AtomicUsize::new(0));

    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let server = tokio::spawn({
        let b_requests = Arc::clone(&b_requests);
        async move {
            let (conn_a, _) = listener.accept().await.expect("accept A");
            let mut serve_a = Box::pin(serve_grpc_ok(conn_a, |_| {}));
            tokio::select! {
                () = &mut serve_a => {}
                _ = drop_a_rx => {}
            }
            drop(serve_a);

            let (conn_b, _) = listener.accept().await.expect("accept B");
            let mut serve_b = Box::pin(serve_grpc_ok(conn_b, move |_| {
                b_requests.fetch_add(1, Ordering::SeqCst);
            }));
            tokio::select! {
                () = &mut serve_b => {}
                _ = stop_b_rx => {}
            }
        }
    });

    let channel = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = channel.shared.dial_gate.lock().await;
    let mut ch_1 = channel.clone();
    let mut ch_delayed = channel.clone();
    let mut caller_1 = Box::pin(call(
        &mut ch_1,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut delayed = Box::pin(call(
        &mut ch_delayed,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller_1).is_pending());
    assert!(futures::poll!(&mut delayed).is_pending());

    drop(held);
    let resp_1 = caller_1.await.expect("caller 1 succeeds on conn A");
    assert_eq!(resp_1.status(), http::StatusCode::OK);
    let mut conn_a = channel.shared.live().expect("conn A published");

    let _ = drop_a_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), async {
        while poll_fn(|cx| conn_a.requests.poll_ready(cx)).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("conn A observed EOF");

    let conn_b = channel
        .shared
        .dial()
        .await
        .expect("replacement conn B published");
    assert!(!Arc::ptr_eq(&conn_a.end, &conn_b.end));

    let resp_delayed = delayed
        .await
        .expect("delayed waiter must use replacement conn B instead of failing on dead A");
    assert_eq!(resp_delayed.status(), http::StatusCode::OK);
    assert_eq!(b_requests.load(Ordering::SeqCst), 1);

    let _ = stop_b_tx.send(());
    server.await.expect("server stopped");
}

#[tokio::test]
async fn evicted_stale_dial_does_not_clobber_live_or_deliver_stale_conn() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let (c2_client, c2_server) = tokio::io::duplex(64 * 1024);
    let c2_hits = Arc::new(AtomicUsize::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only replacement conn2 peer"
    )]
    let c2_peer = tokio::spawn({
        let c2_hits = Arc::clone(&c2_hits);
        async move {
            serve_grpc_ok(c2_server, move |_| {
                c2_hits.fetch_add(1, Ordering::SeqCst);
            })
            .await;
        }
    });

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = channel.shared.dial_gate.lock().await;
    let mut ch_waiter = channel.clone();
    let mut waiter = Box::pin(call(
        &mut ch_waiter,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut waiter).is_pending());

    let evicted = channel
        .shared
        .dial
        .lock()
        .unwrap()
        .pop()
        .expect("dial 1 occupies slot");

    drop(held);
    tokio::time::timeout(Duration::from_secs(5), async {
        while !evicted.task.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("evicted dial finishes");
    assert_eq!(
        peer.connections(),
        1,
        "evicted dial completed its handshake"
    );
    assert!(
        evicted.rx.borrow().is_none(),
        "evicted dial must not publish an outcome after losing its slot"
    );
    assert!(
        channel.shared.live().is_none(),
        "evicted dial must not publish to live after losing its slot"
    );

    let conn2_end = attach_duplex(&channel, c2_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let resp = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("waiter completes")
        .expect("waiter falls through to replacement conn2");
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(
        c2_hits.load(Ordering::SeqCst),
        1,
        "waiter must use live replacement conn2, never unpublished stale dial 1"
    );
    assert!(Arc::ptr_eq(
        &channel.shared.live().expect("conn2 remains live").end,
        &conn2_end,
    ));

    let evicted = Arc::try_unwrap(evicted)
        .ok()
        .expect("evicted slot has no other owners");
    evicted
        .task
        .await
        .expect("evicted dial task exited cleanly without panicking");
    drop(ch_waiter);
    drop(channel);
    c2_peer.abort();
    peer.stop().await;
}

#[tokio::test]
async fn dropping_last_channel_aborts_in_flight_dial_task() {
    let channel = Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT)
        .expect("unconnected channel");
    let held = Arc::clone(&channel.shared.dial_gate).lock_owned().await;
    let mut ch = channel.clone();
    let mut pending = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut pending).is_pending());
    let slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("dial task occupies slot"),
    );
    assert!(!slot.task.is_finished());

    drop(pending);
    drop(ch);
    drop(channel);

    tokio::time::timeout(Duration::from_secs(2), async {
        while !slot.task.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("Shared::drop aborts the in-flight dial task");
    drop(held);
}

#[cfg(feature = "test-util")]
#[tokio::test(start_paused = true)]
async fn preface_h2_error_preserves_transport_failure_across_callers() {
    let channel = Channel::from_connector(|| async {
        let (client_io, server_io) = tokio::io::duplex(64);
        drop(server_io);
        Ok(client_io)
    });
    let held = channel.shared.dial_gate.lock().await;
    let mut ch_a = channel.clone();
    let mut ch_b = channel.clone();
    let mut caller_a = Box::pin(call(
        &mut ch_a,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut caller_b = Box::pin(call(
        &mut ch_b,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller_a).is_pending());
    assert!(futures::poll!(&mut caller_b).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    drop(held);
    let (res_a, res_b) = tokio::join!(caller_a, caller_b);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    for res in [res_a, res_b] {
        let status = tonic::Status::from_error(res.expect_err("preface failure"));
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
        assert!(is_transport_failure(&status), "{status:?}");
        assert_eq!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::BrokenPipe),
            "{status:?}"
        );
    }
}

#[tokio::test]
async fn premature_dial_task_exits_report_aborted_not_timeout() {
    let channel = Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT)
        .expect("unconnected channel");
    let held = Arc::clone(&channel.shared.dial_gate).lock_owned().await;
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller).is_pending());

    let slot1 = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("first dial occupies slot"),
    );
    slot1.task.abort();
    while !slot1.task.is_finished() {
        tokio::task::yield_now().await;
    }

    assert!(futures::poll!(&mut caller).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let slot2 = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("retry dial occupies slot"),
    );
    assert_ne!(slot1.id, slot2.id);
    slot2.task.abort();
    while !slot2.task.is_finished() {
        tokio::task::yield_now().await;
    }

    let err = tokio::time::timeout(Duration::from_secs(2), caller)
        .await
        .expect("aborted dials fail immediately without waiting connect_timeout")
        .expect_err("two premature exits must fail");
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::ConnectionAborted),
        "{status:?}"
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("dial ended without an outcome"),
        "{status:?}"
    );
    assert!(!is_transport_failure(&status), "{status:?}");
    drop(held);
}

#[tokio::test]
async fn delayed_dial_waiter_redials_when_published_connection_died_before_resume() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let (drop_a_tx, drop_a_rx) = oneshot::channel::<()>();
    let (stop_b_tx, stop_b_rx) = oneshot::channel::<()>();
    let b_requests = Arc::new(AtomicUsize::new(0));

    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let server = tokio::spawn({
        let b_requests = Arc::clone(&b_requests);
        async move {
            let (conn_a, _) = listener.accept().await.expect("accept A");
            let mut serve_a = Box::pin(serve_grpc_ok(conn_a, |_| {}));
            tokio::select! {
                () = &mut serve_a => {}
                _ = drop_a_rx => {}
            }
            drop(serve_a);

            let (conn_b, _) = listener.accept().await.expect("accept B");
            let mut serve_b = Box::pin(serve_grpc_ok(conn_b, move |_| {
                b_requests.fetch_add(1, Ordering::SeqCst);
            }));
            tokio::select! {
                () = &mut serve_b => {}
                _ = stop_b_rx => {}
            }
        }
    });

    let channel = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = channel.shared.dial_gate.lock().await;
    let mut ch_1 = channel.clone();
    let mut ch_delayed_1 = channel.clone();
    let mut ch_delayed_2 = channel.clone();
    let mut caller_1 = Box::pin(call(
        &mut ch_1,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut delayed_1 = Box::pin(call(
        &mut ch_delayed_1,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut delayed_2 = Box::pin(call(
        &mut ch_delayed_2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller_1).is_pending());
    assert!(futures::poll!(&mut delayed_1).is_pending());
    assert!(futures::poll!(&mut delayed_2).is_pending());

    drop(held);
    let resp_1 = caller_1.await.expect("caller 1 succeeds on conn A");
    assert_eq!(resp_1.status(), http::StatusCode::OK);
    let mut conn_a = channel.shared.live().expect("conn A published");

    let _ = drop_a_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), async {
        while poll_fn(|cx| conn_a.requests.poll_ready(cx)).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("conn A observed EOF");
    assert!(Arc::ptr_eq(
        &channel
            .shared
            .live()
            .expect("live still points to dead A")
            .end,
        &conn_a.end,
    ));

    let (resp_d1, resp_d2) = tokio::time::timeout(
        Duration::from_secs(5),
        futures::future::join(delayed_1, delayed_2),
    )
    .await
    .expect("delayed waiters complete");
    assert_eq!(
        resp_d1
            .expect("first delayed waiter redials instead of failing on dead A")
            .status(),
        http::StatusCode::OK
    );
    assert_eq!(
        resp_d2
            .expect("second delayed waiter shares replacement redial")
            .status(),
        http::StatusCode::OK
    );
    assert_eq!(b_requests.load(Ordering::SeqCst), 2);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert!(!Arc::ptr_eq(
        &channel.shared.live().expect("live replaced by B").end,
        &conn_a.end,
    ));

    let _ = stop_b_tx.send(());
    server.await.expect("server stopped");
}

#[test]
fn three_concurrent_current_thread_runtimes_each_dial_locally() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_c");

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());

    let mut ch_a = channel.clone();
    let mut ch_b = channel.clone();
    let mut ch_c1 = channel.clone();
    let mut ch_c2 = channel.clone();
    let mut call_a = Box::pin(call(
        &mut ch_a,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut call_b = Box::pin(call(
        &mut ch_b,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut call_c1 = Box::pin(call(
        &mut ch_c1,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut call_c2 = Box::pin(call(
        &mut ch_c2,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut call_a).is_pending());
    });
    rt_b.block_on(async {
        assert!(futures::poll!(&mut call_b).is_pending());
    });
    rt_c.block_on(async {
        assert!(futures::poll!(&mut call_c1).is_pending());
        assert!(futures::poll!(&mut call_c2).is_pending());
    });
    assert_eq!(channel.shared.dial.lock().unwrap().len(), 3);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);

    drop(held);
    rt_a.block_on(async {
        let resp = tokio::time::timeout(Duration::from_secs(5), call_a)
            .await
            .expect("rt_a completes")
            .expect("rt_a succeeds on local dial");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    rt_b.block_on(async {
        let resp = tokio::time::timeout(Duration::from_secs(5), call_b)
            .await
            .expect("rt_b completes")
            .expect("rt_b succeeds on local dial");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    rt_c.block_on(async {
        let (r1, r2) = tokio::time::timeout(
            Duration::from_secs(5),
            futures::future::join(call_c1, call_c2),
        )
        .await
        .expect("rt_c completes");
        assert_eq!(
            r1.expect("rt_c first caller succeeds on local dial")
                .status(),
            http::StatusCode::OK
        );
        assert_eq!(
            r2.expect("rt_c second caller coalesces on local dial")
                .status(),
            http::StatusCode::OK
        );
    });
    assert_eq!(peer.connections(), 3);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);
    assert!(channel.shared.dial.lock().unwrap().is_empty());

    drop(channel);
    drop(ch_a);
    drop(ch_b);
    drop(ch_c1);
    drop(ch_c2);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
    rt_peer.block_on(peer.stop());
}

#[tokio::test(start_paused = true)]
async fn stalled_preface_write_times_out_and_drops_socket_without_waiters() {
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

    let connect_timeout = Duration::from_millis(300);
    for verify_peer in [false, true] {
        let dropped = Arc::new(AtomicBool::new(false));
        let io = StalledWriteIo {
            dropped: Arc::clone(&dropped),
        };
        let dial_deadline = crate::RequestDeadline::after(connect_timeout);
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only detached connect_io task with zero waiters"
        )]
        let task = tokio::spawn(super::connection::connect_io(
            io,
            "127.0.0.1:1".into(),
            dial_deadline,
            verify_peer,
        ));
        tokio::task::yield_now().await;
        assert!(!task.is_finished(), "verify_peer={verify_peer}");
        assert!(
            !dropped.load(Ordering::Acquire),
            "verify_peer={verify_peer}"
        );

        tokio::time::advance(connect_timeout - Duration::from_millis(1)).await;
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

#[tokio::test]
async fn detached_dial_terminates_at_deadline_after_all_waiters_cancel() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair};

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_pem = ca_params.self_signed(&ca_key).expect("ca cert").pem();
    let tls = super::GrpcTlsConfig::from_pem(&[ca_pem.into_bytes()], None)
        .expect("tls config")
        .with_sni_hostname("engine.internal")
        .expect("sni");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind silent listener");
    let addr = listener.local_addr().expect("local addr");
    let (accepted_tx, accepted_rx) = oneshot::channel::<()>();
    let (eof_tx, eof_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only silent TLS peer")]
    let peer = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept stalled dial");
        let _ = accepted_tx.send(());
        let mut buf = [0u8; 256];
        loop {
            match sock.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
        let _ = eof_tx.send(());
    });

    let channel = Channel::unconnected_with_tls(
        &format!("grpcs://{addr}"),
        Duration::from_millis(150),
        &EngineDial::default(),
        Some(tls),
    )
    .expect("grpcs channel");
    let held = channel.shared.dial_gate.lock().await;
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller).is_pending());
    let slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("detached dial occupies slot"),
    );
    drop(caller);
    drop(ch);
    drop(held);

    tokio::time::timeout(Duration::from_secs(5), accepted_rx)
        .await
        .expect("detached dial connected")
        .expect("accepted signal");
    tokio::time::timeout(Duration::from_secs(5), eof_rx)
        .await
        .expect("detached dial dropped socket at deadline without waiters")
        .expect("eof signal");
    tokio::time::timeout(Duration::from_secs(2), async {
        while !slot.task.is_finished() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("detached dial task exited at deadline");
    assert!(channel.shared.dial.lock().unwrap().is_empty());
    assert!(channel.shared.live().is_none());
    peer.await.expect("peer finished");
}

#[tokio::test(start_paused = true)]
async fn delayed_failed_dial_waiter_adopts_newer_live_connection() {
    let (c2_client, c2_server) = tokio::io::duplex(64 * 1024);
    let c2_hits = Arc::new(AtomicUsize::new(0));
    #[expect(clippy::disallowed_methods, reason = "test-only replacement peer")]
    let c2_peer = tokio::spawn({
        let c2_hits = Arc::clone(&c2_hits);
        async move {
            serve_grpc_ok(c2_server, move |_| {
                c2_hits.fetch_add(1, Ordering::SeqCst);
            })
            .await;
        }
    });

    let channel = Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT)
        .expect("unconnected channel");
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let (tx, rx) = watch::channel(None);
    let weak = Arc::downgrade(&channel.shared);
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only failing dial task that completes on release_tx"
    )]
    let task = tokio::spawn(async move {
        let _ = release_rx.await;
        if let Some(shared) = weak.upgrade() {
            let mut current = super::unpoison(&shared.dial);
            if let Some(pos) = current.iter().position(|entry| entry.id == 1) {
                current.swap_remove(pos);
                let err = super::DialFailure::timed_out(&"127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT);
                let _ = tx.send(Some(Err(super::SharedDialError(Arc::new(err)))));
            }
        }
    });
    let dial_deadline = tokio::time::Instant::now() + DEFAULT_CONNECT_TIMEOUT;
    let slot = Arc::new(super::DialSlot {
        id: 1,
        dial_deadline,
        evict_at: dial_deadline,
        rx,
        task,
        current_thread_runtime: End::current_thread_runtime_id(),
        runtime: tokio::runtime::Handle::current().id(),
    });
    channel.shared.dial.lock().unwrap().push(Arc::clone(&slot));

    let mut ch = channel.clone();
    let mut waiter = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut waiter).is_pending());

    let _ = release_tx.send(());
    while !slot.task.is_finished() {
        tokio::task::yield_now().await;
    }
    let _c2_end = attach_duplex(&channel, c2_client, STREAM_WINDOW, CONNECTION_WINDOW).await;

    let resp = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("waiter completes")
        .expect("delayed waiter adopts healthy newer live connection instead of stale dial error");
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(c2_hits.load(Ordering::SeqCst), 1);

    drop(ch);
    drop(channel);
    c2_peer.abort();
}

#[test]
fn migrated_waiter_exhausting_foreign_runtime_dials_reports_clear_error() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_c");

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    let held_a = rt_a.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_a);
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel.shared.live().is_none() || !channel.shared.dial.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a publishes conn_a");
    });
    let conn_a = channel.shared.live().expect("conn_a live");

    let held_b = rt_b.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_b);
    rt_b.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel
                .shared
                .live()
                .is_none_or(|c| Arc::ptr_eq(&c.end, &conn_a.end))
                || !channel.shared.dial.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_b publishes conn_b");
    });

    let err = rt_c.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), caller)
            .await
            .expect("rt_c finishes immediately")
            .expect_err("double runtime migration exhausts retry")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::ConnectionAborted),
        "{status:?}"
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("dial produced a connection on another runtime"),
        "{status:?}"
    );
    assert!(!is_transport_failure(&status), "{status:?}");

    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
    rt_peer.block_on(peer.stop());
}

#[cfg(feature = "test-util")]
#[test]
fn migrated_waiter_consumes_published_preface_failure_across_runtimes() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_c");

    let peer_handle = rt_peer.handle().clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let peer_tasks = Arc::new(Mutex::new(Vec::new()));
    let channel = Channel::from_connector({
        let attempts = Arc::clone(&attempts);
        let peer_tasks = Arc::clone(&peer_tasks);
        move || {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            let peer_handle = peer_handle.clone();
            let peer_tasks = Arc::clone(&peer_tasks);
            async move {
                let (client_io, server_io) = tokio::io::duplex(64 * 1024);
                if attempt == 0 {
                    let task = peer_handle.spawn(serve_grpc_ok(server_io, |_| {}));
                    peer_tasks.lock().unwrap().push(task);
                } else {
                    drop(server_io);
                }
                Ok(client_io)
            }
        }
    });

    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    let held_a = rt_a.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_a);
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel.shared.live().is_none() || !channel.shared.dial.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a publishes conn_a");
    });

    let held_b = rt_b.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    let slot_b = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("rt_b dial occupies slot"),
    );
    drop(held_b);
    rt_b.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !slot_b.task.is_finished() || slot_b.rx.borrow().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_b publishes preface failure");
    });
    assert!(slot_b.rx.borrow().as_ref().is_some_and(Result::is_err));

    let err = rt_c.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), caller)
            .await
            .expect("rt_c consumes published preface failure immediately")
            .expect_err("published preface failure must be returned")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(is_transport_failure(&status), "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::BrokenPipe),
        "{status:?}"
    );
    assert_eq!(dial_failure_without_peer(&status), None, "{status:?}");
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    for task in peer_tasks.lock().unwrap().drain(..) {
        task.abort();
    }
    drop(slot_b);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
    drop(rt_peer);
}

#[test]
fn migrated_waiter_reuses_usable_multi_thread_slot_without_consuming_retry() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_a = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_b");

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    let slot_id = channel
        .shared
        .dial
        .lock()
        .unwrap()
        .first()
        .expect("multi-thread dial occupies slot")
        .id;
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    {
        let slots = channel.shared.dial.lock().unwrap();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].id, slot_id);
    }
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    drop(held);
    let resp = rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(5), caller)
            .await
            .expect("waiter completes on rt_a")
            .expect("usable multi-thread slot must survive A->B->A migration")
    });
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    assert_eq!(peer.connections(), 1);

    let rt_paused = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_paused");
    let gated =
        Channel::unconnected("http://127.0.0.1:1", Duration::from_secs(2)).expect("gated channel");
    let held_gated = rt_a.block_on(Arc::clone(&gated.shared.dial_gate).lock_owned());
    let mut g_ch = gated.clone();
    let mut g_caller = Box::pin(call(
        &mut g_ch,
        request("/health", tonic::body::Body::empty()),
    ));
    rt_a.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    rt_b.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    rt_a.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    assert_eq!(gated.shared.dials.load(Ordering::Acquire), 1);

    let err = rt_paused.block_on(async {
        tokio::time::timeout(Duration::from_secs(10), g_caller)
            .await
            .expect("recreated local timer fires at existing evict_at")
            .expect_err("retry budget remains intact and times out on local dial")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 2s"),
        "{status:?}"
    );
    assert_eq!(gated.shared.dials.load(Ordering::Acquire), 2);

    drop(g_ch);
    drop(gated);
    drop(held_gated);
    drop(ch);
    drop(channel);
    drop(rt_paused);
    drop(rt_a);
    drop(rt_b);
    rt_peer.block_on(peer.stop());
}

#[tokio::test(start_paused = true)]
async fn expired_slot_in_grace_is_excluded_from_new_acquisitions_but_serves_existing_waiters() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let connect_timeout = Duration::from_millis(300);
    let channel = Channel::unconnected(&peer.url, connect_timeout).expect("unconnected channel");
    let held = channel.shared.dial_gate.lock().await;

    let mut ch1 = channel.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    drop(first);
    drop(ch1);

    tokio::time::advance(Duration::from_millis(310)).await;

    let mut ch2 = channel.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let active_ids: Vec<u64> = channel
        .shared
        .dial
        .lock()
        .unwrap()
        .iter()
        .map(|s| s.id)
        .collect();
    assert_eq!(active_ids, vec![1, 2]);

    drop(held);
    let resp = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .expect("fresh caller completes")
        .expect("fresh caller spawns new dial instead of inheriting expired slot");
    assert_eq!(resp.status(), http::StatusCode::OK);
    tokio::time::timeout(Duration::from_secs(2), async {
        while !channel.shared.dial.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("both slots drain");
    assert_eq!(peer.connections(), 1);
    peer.stop().await;

    let grace_channel =
        Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("grace channel");
    let held_grace = grace_channel.shared.dial_gate.lock().await;
    let started = tokio::time::Instant::now();
    let mut g_ch = grace_channel.clone();
    let mut existing = Box::pin(call(
        &mut g_ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut existing).is_pending());
    tokio::time::advance(Duration::from_millis(310)).await;
    drop(held_grace);
    let err = existing
        .await
        .expect_err("existing waiter receives slot's own timeout during eviction grace");
    assert_eq!(started.elapsed(), Duration::from_millis(310));
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 300ms")
    );
}

#[test]
fn migrated_rpc_rejoins_pending_compatible_slot_across_current_thread_runtimes() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_c");

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial_gate).lock_owned());
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert_eq!(channel.shared.dial.lock().unwrap().len(), 2);

    drop(held);
    let resp = rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(5), caller)
            .await
            .expect("caller completes on rt_a")
            .expect("A -> B -> A rejoins A's still-pending compatible slot")
    });
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    let gated = Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("gated channel");
    let held_gated = rt_a.block_on(Arc::clone(&gated.shared.dial_gate).lock_owned());
    let mut g_ch = gated.clone();
    let mut g_caller = Box::pin(call(
        &mut g_ch,
        request("/health", tonic::body::Body::empty()),
    ));
    rt_a.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    rt_b.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    rt_a.block_on(async {
        assert!(futures::poll!(&mut g_caller).is_pending());
    });
    let err = rt_c.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), g_caller)
            .await
            .expect("rt_c fails immediately when retry spawn is exhausted")
            .expect_err("A -> B -> A -> C without C slot hits retry limit")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::ConnectionAborted)
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("dial produced a connection on another runtime")
    );
    assert_eq!(gated.shared.dials.load(Ordering::Acquire), 2);

    drop(g_ch);
    drop(gated);
    drop(held_gated);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
    rt_peer.block_on(peer.stop());
}

#[test]
fn current_thread_waiter_adopts_globally_published_multi_thread_connection() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let peer = rt_peer.block_on(OkPeer::start("127.0.0.1:0"));
    let rt_ct = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_ct");
    let rt_mt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_mt");

    let channel =
        Channel::unconnected(&peer.url, Duration::from_secs(10)).expect("unconnected channel");
    let (_hold_tx, hold_rx) = oneshot::channel::<()>();
    let (_tx, rx) = watch::channel(None);
    let ct_slot = rt_ct.block_on(async {
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only stalled current-thread dial"
        )]
        let task = tokio::spawn(async move {
            let _ = hold_rx.await;
        });
        let dial_deadline = crate::RequestDeadline::after(Duration::from_secs(10)).at();
        Arc::new(super::DialSlot {
            id: 1,
            dial_deadline,
            evict_at: dial_deadline + super::DIAL_SLOT_GRACE,
            rx,
            task,
            current_thread_runtime: End::current_thread_runtime_id(),
            runtime: tokio::runtime::Handle::current().id(),
        })
    });
    channel.shared.dials.store(1, Ordering::Release);
    channel
        .shared
        .dial
        .lock()
        .unwrap()
        .push(Arc::clone(&ct_slot));

    let (ct_parked_tx, ct_parked_rx) = mpsc::channel::<()>();
    let mut ch_ct = channel.clone();
    let ct_thread = std::thread::spawn(move || {
        rt_ct.block_on(async move {
            let mut rpc = Box::pin(call(
                &mut ch_ct,
                request("/health", tonic::body::Body::empty()),
            ));
            assert!(futures::poll!(&mut rpc).is_pending());
            let _ = ct_parked_tx.send(());
            let resp = tokio::time::timeout(Duration::from_secs(2), rpc)
                .await
                .expect("current-thread waiter must wake immediately on global publish")
                .expect("current-thread waiter adopts multi-thread connection");
            assert_eq!(resp.status(), http::StatusCode::OK);
        });
        rt_ct
    });
    ct_parked_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("ct waiter parked on stalled slot");

    let mut ch_mt = channel.clone();
    rt_mt.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut ch_mt, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("multi-thread caller completes")
        .expect("multi-thread caller connects");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    let rt_ct = ct_thread
        .join()
        .expect("current-thread waiter thread succeeded");
    assert!(!ct_slot.task.is_finished());
    assert_eq!(peer.connections(), 1);

    drop(ct_slot);
    drop(ch_mt);
    drop(channel);
    drop(rt_ct);
    drop(rt_mt);
    rt_peer.block_on(peer.stop());
}

#[cfg(feature = "test-util")]
#[test]
fn current_thread_waiter_on_stalled_connector_adopts_multi_thread_connection() {
    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let rt_ct = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_ct");
    let rt_mt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_mt");

    let peer_handle = rt_peer.handle().clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let hits = Arc::new(AtomicUsize::new(0));
    let peer_tasks = Arc::new(Mutex::new(Vec::new()));
    let (ct_entered_tx, ct_entered_rx) = mpsc::channel::<()>();
    let (_release_ct_tx, release_ct_rx) = oneshot::channel::<()>();
    let ct_entered_tx = Arc::new(Mutex::new(Some(ct_entered_tx)));
    let release_ct_rx = Arc::new(Mutex::new(Some(release_ct_rx)));

    let channel = Channel::from_connector({
        let attempts = Arc::clone(&attempts);
        let hits = Arc::clone(&hits);
        let peer_tasks = Arc::clone(&peer_tasks);
        let ct_entered_tx = Arc::clone(&ct_entered_tx);
        let release_ct_rx = Arc::clone(&release_ct_rx);
        move || {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            let peer_handle = peer_handle.clone();
            let hits = Arc::clone(&hits);
            let peer_tasks = Arc::clone(&peer_tasks);
            let entered = ct_entered_tx.lock().unwrap().take();
            let release = if attempt == 0 {
                release_ct_rx.lock().unwrap().take()
            } else {
                None
            };
            async move {
                if let Some(release) = release {
                    if let Some(tx) = entered {
                        let _ = tx.send(());
                    }
                    let _ = release.await;
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "stalled connector"));
                }
                let (client_io, server_io) = tokio::io::duplex(64 * 1024);
                let task = peer_handle.spawn(serve_grpc_ok(server_io, move |_| {
                    hits.fetch_add(1, Ordering::SeqCst);
                }));
                peer_tasks.lock().unwrap().push(task);
                Ok(client_io)
            }
        }
    });

    let mut ch_ct = channel.clone();
    let ct_thread = std::thread::spawn(move || {
        rt_ct.block_on(async move {
            let resp = tokio::time::timeout(
                Duration::from_secs(2),
                call(&mut ch_ct, request("/health", tonic::body::Body::empty())),
            )
            .await
            .expect("current-thread RPC must wake immediately when multi-thread dial publishes")
            .expect("current-thread RPC adopts healthy multi-thread connection");
            assert_eq!(resp.status(), http::StatusCode::OK);
        });
        rt_ct
    });
    ct_entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("current-thread dial entered stalled connector");
    let ct_slot = Arc::clone(
        channel
            .shared
            .dial
            .lock()
            .unwrap()
            .first()
            .expect("stalled current-thread dial occupies slot 1"),
    );
    assert_eq!(ct_slot.id, 1);

    let mut ch_mt = channel.clone();
    rt_mt.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut ch_mt, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("multi-thread RPC completes")
        .expect("multi-thread RPC connects");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    let rt_ct = ct_thread
        .join()
        .expect("current-thread waiter adopted multi-thread connection");
    assert!(!ct_slot.task.is_finished());
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    for task in peer_tasks.lock().unwrap().drain(..) {
        task.abort();
    }
    drop(ct_slot);
    drop(ch_mt);
    drop(channel);
    drop(rt_ct);
    drop(rt_mt);
    drop(rt_peer);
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
