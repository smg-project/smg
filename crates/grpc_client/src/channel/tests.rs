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
use smg_worker::worker::EngineDial;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, DuplexStream},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    task::coop::{consume_budget, has_budget_remaining},
};
use tonic::codegen::{http, Body as _, Bytes, Service};

use super::{
    bearer,
    connection::{
        drive, open, spent_clock_waker, Connection, End, CLOCK_POLLS, CONNECTION_WINDOW,
        KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, KV_EVENT_CONNECTION_WINDOW, KV_EVENT_STREAM_WINDOW,
        KV_MIN_FRAME_BYTES, STREAM_WINDOW,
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

#[tokio::test]
async fn kv_event_sibling_advertises_4mib_stream_window_and_preserves_auth() {
    struct Guard(AtomicBool);
    impl smg_worker::worker::GrpcSendPolicy for Guard {
        fn check(&self) -> Result<(), &'static str> {
            if self.0.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err("policy denied")
            }
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let url = format!("http://{addr}");
    let dial = EngineDial::for_key(Some("kv-secret"))
        .with_policy_guard(Some(Guard(AtomicBool::new(false))));

    let accept_windows = || async {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut preface = [0u8; 24];
        sock.read_exact(&mut preface).await.expect("read preface");
        assert_eq!(&preface[..16], b"PRI * HTTP/2.0\r\n");
        let (kind, _flags, _id, payload) = read_frame(&mut sock).await.expect("settings");
        assert_eq!(kind, 0x4);
        let (entries, _) = payload.as_chunks::<6>();
        let stream_window = entries
            .iter()
            .find(|e| u16::from_be_bytes([e[0], e[1]]) == 0x4)
            .map(|e| u32::from_be_bytes([e[2], e[3], e[4], e[5]]));
        let (wu_kind, _wu_flags, wu_id, wu_payload) =
            read_frame(&mut sock).await.expect("window update");
        assert_eq!(wu_kind, 0x8);
        assert_eq!(wu_id, 0);
        let conn_window = u32::from_be_bytes(wu_payload[..4].try_into().unwrap()) + 65_535;
        (stream_window, conn_window)
    };

    let ((main_window, main_conn_window), main_res) = tokio::join!(
        accept_windows(),
        super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
    );
    let main = main_res.expect("main channel");
    assert_eq!(main_window, Some(STREAM_WINDOW));
    assert_eq!(main_conn_window, CONNECTION_WINDOW);

    let mut kv = main.kv_event_sibling();
    assert_eq!(kv.shared.authorization, main.shared.authorization);
    assert!(kv.policy.is_some());
    assert!(kv.shared.live.lock().unwrap().is_none());

    let (kv_res, (kv_window, kv_conn_window)) = tokio::join!(
        call(
            &mut kv,
            request("/kv/Subscribe", tonic::body::Body::empty())
        ),
        accept_windows()
    );
    let err = kv_res.expect_err("denied policy rejects call");
    assert_eq!(
        super::policy_refusal(&tonic::Status::from_error(err)),
        Some("policy denied")
    );
    assert_eq!(kv_window, Some(KV_EVENT_STREAM_WINDOW));
    assert_eq!(KV_EVENT_STREAM_WINDOW, 4 * 1024 * 1024);
    assert_eq!(kv_conn_window, KV_EVENT_CONNECTION_WINDOW);
}

#[test]
fn kv_event_sibling_retains_primary_for_hostnames_and_preserves_tls_for_ips() {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyPair};

    for hostname in [
        "grpc://smg-worker-vllm:50051",
        "http://worker.default.svc.cluster.local:50051",
        "http://localhost:50051",
    ] {
        let ch = Channel::unconnected(hostname, DEFAULT_CONNECT_TIMEOUT).expect("hostname channel");
        let kv = ch.kv_event_sibling();
        assert!(
            Arc::ptr_eq(&ch.shared, &kv.shared),
            "hostname {hostname} must retain primary channel"
        );
    }

    for ip in ["grpc://127.0.0.1:50051", "grpc://[::1]:50051"] {
        let ch = Channel::unconnected(ip, DEFAULT_CONNECT_TIMEOUT).expect("ip channel");
        let kv = ch.kv_event_sibling();
        assert!(!Arc::ptr_eq(&ch.shared, &kv.shared), "ip {ip} gets sibling");
        assert!(ch.shared.kv.primary.is_none());
        assert!(kv.shared.kv.primary.is_some());
    }

    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_pem = ca_params.self_signed(&ca_key).expect("ca cert").pem();
    let tls = super::GrpcTlsConfig::from_pem(&[ca_pem.into_bytes()], None)
        .expect("tls config")
        .with_sni_hostname("engine.internal")
        .expect("sni");

    let tls_host = Channel::unconnected_with_tls(
        "grpcs://smg-worker-vllm:50051",
        DEFAULT_CONNECT_TIMEOUT,
        &EngineDial::default(),
        Some(tls.clone()),
    )
    .expect("tls hostname channel");
    assert!(Arc::ptr_eq(
        &tls_host.shared,
        &tls_host.kv_event_sibling().shared
    ));

    let tls_ip = Channel::unconnected_with_tls(
        "grpcs://127.0.0.1:50051",
        DEFAULT_CONNECT_TIMEOUT,
        &EngineDial::default(),
        Some(tls),
    )
    .expect("tls ip channel");
    let tls_kv = tls_ip.kv_event_sibling();
    assert!(!Arc::ptr_eq(&tls_ip.shared, &tls_kv.shared));
    assert!(tls_kv.shared.tls.is_some());
    assert!(tls_kv.shared.kv.primary.is_some());
}

#[derive(Debug)]
enum BlastOutcome {
    ClientGoAway(h2::Reason),
    StillOpen,
}

struct CountingRead {
    io: DuplexStream,
    read: Arc<AtomicUsize>,
}

impl tokio::io::AsyncRead for CountingRead {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let poll = Pin::new(&mut self.io).poll_read(cx, buf);
        let delta = buf.filled().len() - before;
        if delta > 0 {
            self.read.fetch_add(delta, Ordering::Release);
        }
        poll
    }
}

impl tokio::io::AsyncWrite for CountingRead {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

async fn blast_unread_data_frames(
    stream_window: u32,
    connection_window: u32,
    streams: usize,
    frames: usize,
    frame: Bytes,
) -> BlastOutcome {
    // Keep the HTTP/2 exchange in memory: closing TCP with unread DATA can surface as a connection
    // reset on macOS instead of the GOAWAY.
    let (client_io, server_io) = tokio::io::duplex(256 * 1024);
    let bytes_read = Arc::new(AtomicUsize::new(0));
    let client_io = CountingRead {
        io: client_io,
        read: Arc::clone(&bytes_read),
    };
    let wire_target = streams * (stream_window as usize / frame.len()) * (9 + frame.len());

    #[expect(clippy::disallowed_methods, reason = "test-only h2 peer, joined below")]
    let server = tokio::spawn(async move {
        let mut conn = h2::server::handshake(server_io)
            .await
            .expect("h2 handshake");
        let mut sends = Vec::with_capacity(streams);
        for _ in 0..streams {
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
            sends.push(
                respond
                    .send_response(response, false)
                    .expect("send headers"),
            );
        }
        for send in &mut sends {
            send.reserve_capacity(frames * frame.len());
            for sent in 0..frames {
                // Every frame must be queued; a short blast would let `StillOpen` below pass vacuously.
                send.send_data(frame.clone(), false)
                    .unwrap_or_else(|err| panic!("send_data failed after {sent} frames: {err}"));
            }
        }
        match tokio::time::timeout(Duration::from_secs(30), conn.accept()).await {
            Ok(Some(Ok((_req, mut respond)))) => {
                let response = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .header("grpc-status", "0")
                    .body(())
                    .expect("probe response");
                let _ = respond.send_response(response, true);
                let _ = tokio::time::timeout(Duration::from_secs(5), conn.accept()).await;
                BlastOutcome::StillOpen
            }
            Ok(Some(Err(err))) if err.is_go_away() && err.is_remote() => {
                BlastOutcome::ClientGoAway(err.reason().expect("go_away reason"))
            }
            Ok(Some(Err(err))) if err.is_io() => BlastOutcome::StillOpen,
            Ok(Some(Err(err))) => panic!("unexpected h2 error: {err}"),
            Ok(None) => BlastOutcome::StillOpen,
            Err(_elapsed) => panic!("blast timed out before delivering windows or GOAWAY"),
        }
    });

    let (requests, mut driver) = open(client_io, stream_window, connection_window)
        .await
        .expect("h2 handshake");
    let pings = driver.ping_pong().expect("the connection's pings");
    let end = Arc::new(End::default());
    let ended = Arc::clone(&end);
    let (driver_tx, mut driver_rx) = oneshot::channel();
    #[expect(clippy::disallowed_methods, reason = "test-only connection task")]
    tokio::spawn(async move {
        let res = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
        let _ = driver_tx.send(res);
    });
    let mut channel = Channel::unconnected("http://unused.invalid", DEFAULT_CONNECT_TIMEOUT)
        .expect("a plain origin");
    *channel
        .shared
        .live
        .lock()
        .expect("the test channel's connection lock") = Some(Connection { requests, end });

    let mut unread_bodies = Vec::with_capacity(streams);
    for _ in 0..streams {
        let response = call(
            &mut channel,
            request("/smg.test.Blast/Stream", tonic::body::Body::empty()),
        )
        .await
        .expect("response headers");
        unread_bodies.push(response.into_body());
    }

    let go_away_reason = |res: Result<(), BoxError>| match res {
        Err(err) => err
            .downcast_ref::<h2::Error>()
            .filter(|e| e.is_go_away())
            .and_then(h2::Error::reason)
            .unwrap_or_else(|| panic!("unexpected client driver exit: {err:?}")),
        Ok(()) => panic!("client driver exited cleanly during blast"),
    };

    let client_outcome = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Ok(res) = driver_rx.try_recv() {
                return BlastOutcome::ClientGoAway(go_away_reason(res));
            }
            if bytes_read.load(Ordering::Acquire) >= wire_target {
                let probe = call(
                    &mut channel,
                    request("/smg.test.Blast/Probe", tonic::body::Body::empty()),
                )
                .await;
                return match probe {
                    Ok(resp) => {
                        assert_eq!(resp.status(), http::StatusCode::OK);
                        BlastOutcome::StillOpen
                    }
                    Err(_) => BlastOutcome::ClientGoAway(go_away_reason(
                        driver_rx.await.expect("client driver result"),
                    )),
                };
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("client observed full unread windows or GOAWAY");

    drop(unread_bodies);
    drop(channel);
    let server_outcome = server.await.expect("server task");
    match (client_outcome, server_outcome) {
        (BlastOutcome::ClientGoAway(r), _) | (_, BlastOutcome::ClientGoAway(r)) => {
            BlastOutcome::ClientGoAway(r)
        }
        (BlastOutcome::StillOpen, BlastOutcome::StillOpen) => BlastOutcome::StillOpen,
    }
}

#[tokio::test]
async fn oversized_stream_window_goaways_on_unread_token_frames() {
    const MIB: u32 = 1024 * 1024;
    let outcome =
        blast_unread_data_frames(16 * MIB, 32 * MIB, 1, 70_000, Bytes::from_static(b"x")).await;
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
        1,
        STREAM_WINDOW as usize + 1_024,
        Bytes::from_static(b"x"),
    )
    .await;
    assert!(
        matches!(outcome, BlastOutcome::StillOpen),
        "expected the connection to survive, got {outcome:?}"
    );
}

#[tokio::test]
async fn kv_event_profile_survives_three_concurrent_unread_load_only_streams() {
    use prost::Message as _;

    let batch = crate::common_proto::KvEventBatch {
        load: Some(crate::common_proto::EngineLoad {
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut payload = Vec::new();
    batch.encode(&mut payload).expect("encode load_only batch");
    let mut grpc_frame = Vec::with_capacity(5 + payload.len());
    grpc_frame.push(0);
    grpc_frame.extend_from_slice(&(u32::try_from(payload.len()).unwrap()).to_be_bytes());
    grpc_frame.extend_from_slice(&payload);
    assert_eq!(grpc_frame.len(), 9);
    assert!(grpc_frame.len() >= KV_MIN_FRAME_BYTES);
    let frame = Bytes::from(grpc_frame);
    let frames_per_stream = (KV_EVENT_STREAM_WINDOW as usize / frame.len()) + 64;

    let too_small = blast_unread_data_frames(
        KV_EVENT_STREAM_WINDOW,
        CONNECTION_WINDOW,
        3,
        frames_per_stream,
        frame.clone(),
    )
    .await;
    assert!(
        matches!(
            too_small,
            BlastOutcome::ClientGoAway(h2::Reason::ENHANCE_YOUR_CALM)
        ),
        "512 MiB connection window should exhaust h2 budget on three 9-byte streams, got {too_small:?}"
    );

    let ok = blast_unread_data_frames(
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
        3,
        frames_per_stream,
        frame,
    )
    .await;
    assert!(
        matches!(ok, BlastOutcome::StillOpen),
        "KV-event connection should survive three unread 9-byte load_only streams, got {ok:?}"
    );
}

async fn attach_duplex(ch: &Channel, io: DuplexStream, sw: u32, cw: u32) -> Arc<End> {
    let (requests, mut driver) = open(io, sw, cw).await.expect("h2 handshake");
    let pings = driver.ping_pong().expect("pings");
    let end = Arc::new(End::default());
    end.note_rx(true);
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
        *channel.shared.dial.lock().unwrap() = Some(Arc::new(channel.shared.spawn_dial(rt)));
    });
    drop(rt1);

    assert!(channel
        .shared
        .dial
        .lock()
        .unwrap()
        .as_ref()
        .expect("unpolled task left finished handle")
        .task
        .is_finished());

    rt2.block_on(async {
        let resp = call(&mut channel, request("/health", tonic::body::Body::empty()))
            .await
            .expect("surviving channel discards dead dial task and connects on new runtime");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });

    rt2.block_on(peer.stop());
}

#[test]
fn parked_runtime_dial_expires_and_never_clobbers_replacement() {
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");
    let peer = rt2.block_on(OkPeer::start("127.0.0.1:0"));
    let mut channel =
        Channel::unconnected(&peer.url, Duration::from_millis(50)).expect("unconnected channel");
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

    assert!(!channel
        .shared
        .dial
        .lock()
        .unwrap()
        .as_ref()
        .expect("parked dial occupies slot")
        .task
        .is_finished());

    rt2.block_on(async {
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut channel, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("rt2 must not hang behind parked rt1")
        .expect("rt2 replaces expired dial task and connects");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });

    let live_after_rt2 = channel.shared.live().expect("rt2 published connection");
    assert_eq!(peer.connections(), 1);
    assert!(channel.shared.dials.load(Ordering::Acquire) > 1);

    rt1.block_on(async {
        tokio::task::yield_now().await;
    });
    assert_eq!(peer.connections(), 1);
    assert!(Arc::ptr_eq(
        &channel.shared.live().expect("live stays set").end,
        &live_after_rt2.end,
    ));

    drop(parked_rpc);
    drop(rt1);
    rt2.block_on(peer.stop());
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
        .take()
        .expect("dial 1 occupies slot");
    let conn2_end = attach_duplex(&channel, c2_client, STREAM_WINDOW, CONNECTION_WINDOW).await;

    drop(held);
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

    drop(evicted);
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
            .as_ref()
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

async fn subscribe_rpc(
    primary: &Channel,
    path: &'static str,
) -> Result<http::Response<RecvBody>, tonic::Status> {
    primary
        .subscribe_kv(|mut ch| async move {
            let resp = call(&mut ch, request(path, tonic::body::Body::empty()))
                .await
                .map_err(tonic::Status::from_error)?;
            if let Some(status) = tonic::Status::from_header_map(resp.headers()) {
                if status.code() != tonic::Code::Ok {
                    return Err(status);
                }
            }
            Ok(resp)
        })
        .await
}

async fn probe_rpc(primary: &Channel, path: &'static str) -> Result<(), tonic::Status> {
    use http_body_util::BodyExt as _;

    let ch = primary.clone();
    primary
        .shared
        .probe(tonic::Request::new(()), move |req| async move {
            let mut ch = ch;
            let (_, ext, ()) = req.into_parts();
            let mut http_req = request(path, tonic::body::Body::empty());
            *http_req.extensions_mut() = ext;
            let resp = call(&mut ch, http_req)
                .await
                .map_err(tonic::Status::from_error)?;
            if let Some(status) = tonic::Status::from_header_map(resp.headers()) {
                if status.code() != tonic::Code::Ok {
                    return Err(status);
                }
            }
            let collected = resp
                .into_body()
                .collect()
                .await
                .map_err(tonic::Status::from_error)?;
            if let Some(status) = collected
                .trailers()
                .and_then(tonic::Status::from_header_map)
            {
                if status.code() != tonic::Code::Ok {
                    return Err(status);
                }
            }
            Ok(())
        })
        .await
}

#[tokio::test]
async fn kv_event_sibling_falls_back_to_primary_when_new_sockets_are_refused() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let primary_requests = Arc::new(AtomicUsize::new(0));
    let (accepted_tx, accepted_rx) = oneshot::channel();
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let server = tokio::spawn({
        let primary_requests = Arc::clone(&primary_requests);
        async move {
            let (primary_io, _) = listener.accept().await.expect("accept primary");
            drop(listener);
            let _ = accepted_tx.send(());
            let mut serve = Box::pin(serve_grpc_ok(primary_io, move |_| {
                primary_requests.fetch_add(1, Ordering::SeqCst);
            }));
            tokio::select! {
                () = &mut serve => {}
                _ = stop_rx => {}
            }
        }
    });

    let main = super::connect_channel(&url)
        .await
        .expect("primary connects");
    accepted_rx.await.expect("listener closed after primary");

    let kv = main.kv_event_sibling();
    assert!(!Arc::ptr_eq(&main.shared, &kv.shared));

    let response = subscribe_rpc(&main, "/kv/Subscribe")
        .await
        .expect("sibling falls back to healthy primary when new sockets are refused");
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(primary_requests.load(Ordering::SeqCst), 1);
    assert!(kv.shared.live.lock().unwrap().is_none());

    let _ = stop_tx.send(());
    server.await.expect("server stopped");
    let mut live = main.shared.live().expect("primary had live connection");
    tokio::time::timeout(Duration::from_secs(2), async {
        while poll_fn(|cx| live.requests.poll_ready(cx)).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("primary driver observed EOF");

    let status = subscribe_rpc(&main, "/kv/Subscribe")
        .await
        .expect_err("real endpoint death still fails when primary is also dead");
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert!(!is_transport_failure(&status));
}

#[tokio::test(start_paused = true)]
async fn kv_event_sibling_falls_back_to_primary_when_sibling_dial_stalls() {
    let make_primary = |connect_timeout: Duration,
                        primary_delay: Duration,
                        requests: Arc<AtomicUsize>| async move {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        #[expect(clippy::disallowed_methods, reason = "test-only peer")]
        tokio::spawn(async move {
            let mut conn = h2::server::handshake(server_io)
                .await
                .expect("h2 handshake");
            while let Some(Ok((_req, mut respond))) = conn.accept().await {
                requests.fetch_add(1, Ordering::SeqCst);
                if !primary_delay.is_zero() {
                    tokio::time::sleep(primary_delay).await;
                }
                let response = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .header("grpc-status", "0")
                    .body(())
                    .expect("response");
                let _ = respond.send_response(response, true);
            }
        });
        let (h2_requests, mut driver) = open(client_io, STREAM_WINDOW, CONNECTION_WINDOW)
            .await
            .expect("h2 handshake");
        let pings = driver.ping_pong().expect("pings");
        let end = Arc::new(End::default());
        let ended = Arc::clone(&end);
        #[expect(clippy::disallowed_methods, reason = "test-only connection task")]
        tokio::spawn(async move {
            let _ = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
        });
        let primary = Channel::unconnected("http://127.0.0.1:1", connect_timeout)
            .expect("ip-literal primary");
        *primary.shared.live.lock().unwrap() = Some(Connection {
            requests: h2_requests,
            end,
        });
        primary
    };

    let primary_delay = Duration::from_millis(100);
    let contact_grace = Duration::from_millis(500);
    let primary_requests = Arc::new(AtomicUsize::new(0));
    let primary = make_primary(
        DEFAULT_CONNECT_TIMEOUT,
        primary_delay,
        Arc::clone(&primary_requests),
    )
    .await;
    let kv = primary.kv_event_sibling();
    assert!(!Arc::ptr_eq(&primary.shared, &kv.shared));
    assert!(super::SIBLING_FALLBACK_WAIT < contact_grace);

    let wake = tokio::sync::Notify::new();
    wake.notify_one();
    let held = Arc::clone(&kv.shared.dial_gate).lock_owned().await;
    let started = tokio::time::Instant::now();
    let response = tokio::select! {
        res = subscribe_rpc(&primary, "/kv/Subscribe") => res.expect("primary fallback succeeds"),
        () = async {
            wake.notified().await;
            tokio::time::sleep(contact_grace).await;
        } => panic!("pending contact notification cancelled subscribe before primary fallback finished"),
    };
    let elapsed = started.elapsed();
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(primary_requests.load(Ordering::SeqCst), 1);
    assert_eq!(elapsed, super::SIBLING_FALLBACK_WAIT + primary_delay);
    assert!(elapsed < contact_grace);
    assert!(kv.shared.live.lock().unwrap().is_none());
    drop(kv);
    drop(primary);
    drop(held);

    let short_timeout = Duration::from_millis(10);
    let short_requests = Arc::new(AtomicUsize::new(0));
    let primary_short =
        make_primary(short_timeout, Duration::ZERO, Arc::clone(&short_requests)).await;
    let kv_short = primary_short.kv_event_sibling();
    let held_short = Arc::clone(&kv_short.shared.dial_gate).lock_owned().await;
    let started_short = tokio::time::Instant::now();
    let response_short = subscribe_rpc(&primary_short, "/kv/Subscribe")
        .await
        .expect("short connect_timeout falls back to primary");
    assert_eq!(response_short.status(), http::StatusCode::OK);
    assert_eq!(short_requests.load(Ordering::SeqCst), 1);
    assert_eq!(started_short.elapsed(), short_timeout);
    drop(kv_short);
    drop(primary_short);
    drop(held_short);
}

#[tokio::test]
async fn kv_event_sibling_fallback_handles_refused_stream_stalled_headers_and_preserves_refusals() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let primary_requests = Arc::new(AtomicUsize::new(0));
    let sibling_streams = Arc::new(AtomicUsize::new(0));
    let (stop_tx, stop_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let server = tokio::spawn({
        let primary_requests = Arc::clone(&primary_requests);
        let sibling_streams = Arc::clone(&sibling_streams);
        async move {
            let (primary_io, _) = listener.accept().await.expect("accept primary");
            #[expect(clippy::disallowed_methods, reason = "test-only primary conn")]
            let primary_task = tokio::spawn(serve_grpc_ok(primary_io, move |_| {
                primary_requests.fetch_add(1, Ordering::SeqCst);
            }));

            let (sibling_io, _) = listener.accept().await.expect("accept sibling");
            let mut conn = h2::server::handshake(sibling_io)
                .await
                .expect("sibling h2 handshake");
            let mut held_responders = Vec::new();
            let mut stop_rx = stop_rx;
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    next = conn.accept() => {
                        let Some(Ok((req, mut respond))) = next else { break; };
                        sibling_streams.fetch_add(1, Ordering::SeqCst);
                        match req.uri().path() {
                            "/kv/RefusedStream" => {
                                respond.send_reset(h2::Reason::REFUSED_STREAM);
                            }
                            "/kv/StallHeaders" => {
                                held_responders.push(respond);
                            }
                            "/kv/Unimplemented" => {
                                let resp = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "12")
                                    .header("grpc-message", "not supported")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(resp, true);
                            }
                            "/kv/EngineUnavailable" => {
                                let resp = http::Response::builder()
                                    .status(200)
                                    .header("content-type", "application/grpc")
                                    .header("grpc-status", "14")
                                    .header("grpc-message", "engine busy")
                                    .body(())
                                    .expect("response");
                                let _ = respond.send_response(resp, true);
                            }
                            other => panic!("unexpected path: {other}"),
                        }
                    }
                }
            }
            drop(held_responders);
            primary_task.abort();
        }
    });

    let main = super::connect_channel(&url)
        .await
        .expect("primary connects");

    let resp = subscribe_rpc(&main, "/kv/RefusedStream")
        .await
        .expect("REFUSED_STREAM on sibling falls back to primary");
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(sibling_streams.load(Ordering::SeqCst), 1);
    assert_eq!(primary_requests.load(Ordering::SeqCst), 1);

    let resp = subscribe_rpc(&main, "/kv/StallHeaders")
        .await
        .expect("sibling that accepts TCP/h2 but never sends headers falls back to primary");
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(sibling_streams.load(Ordering::SeqCst), 2);
    assert_eq!(primary_requests.load(Ordering::SeqCst), 2);

    let unimpl = subscribe_rpc(&main, "/kv/Unimplemented")
        .await
        .expect_err("genuine Unimplemented from engine must not retry on primary");
    assert_eq!(unimpl.code(), tonic::Code::Unimplemented);
    assert_eq!(unimpl.message(), "not supported");
    assert_eq!(primary_requests.load(Ordering::SeqCst), 2);

    let busy = subscribe_rpc(&main, "/kv/EngineUnavailable")
        .await
        .expect_err("genuine engine Unavailable must not retry on primary");
    assert_eq!(busy.code(), tonic::Code::Unavailable);
    assert_eq!(busy.message(), "engine busy");
    assert_eq!(primary_requests.load(Ordering::SeqCst), 2);

    struct Deny(Arc<AtomicUsize>);
    impl smg_worker::worker::GrpcSendPolicy for Deny {
        fn check(&self) -> Result<(), &'static str> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err("policy denied")
        }
    }
    let policy_checks = Arc::new(AtomicUsize::new(0));
    let denied = Channel::from_shared(
        Arc::clone(&main.shared),
        &EngineDial::default().with_policy_guard(Some(Deny(Arc::clone(&policy_checks)))),
    );
    let policy_err = subscribe_rpc(&denied, "/kv/RefusedStream")
        .await
        .expect_err("local policy refusal must not retry on primary");
    assert_eq!(super::policy_refusal(&policy_err), Some("policy denied"));
    assert_eq!(policy_checks.load(Ordering::SeqCst), 1);
    assert_eq!(primary_requests.load(Ordering::SeqCst), 2);

    let _ = stop_tx.send(());
    server.await.expect("server stopped");
}

#[tokio::test]
async fn kv_event_sibling_post_headers_drop_fails_over_to_primary_when_primary_is_healthy() {
    use http_body_util::BodyExt as _;

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let primary_paths = Arc::new(Mutex::new(Vec::<String>::new()));
    let (drop_sib_tx, drop_sib_rx) = oneshot::channel::<()>();
    let (drop_both_tx, drop_both_rx) = oneshot::channel::<()>();
    let (primary_stop_tx, primary_stop_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only peer, joined below")]
    let server = tokio::spawn({
        let primary_paths = Arc::clone(&primary_paths);
        async move {
            let (primary_io, _) = listener.accept().await.expect("accept primary");
            #[expect(clippy::disallowed_methods, reason = "test-only primary conn")]
            let primary_task = tokio::spawn(async move {
                let mut serve = Box::pin(serve_grpc_ok(primary_io, move |req| {
                    primary_paths
                        .lock()
                        .unwrap()
                        .push(req.uri().path().to_string());
                }));
                tokio::select! {
                    () = &mut serve => {}
                    _ = primary_stop_rx => {}
                }
            });

            let (sib1_io, _) = listener.accept().await.expect("accept sibling 1");
            let mut sib1 = h2::server::handshake(sib1_io)
                .await
                .expect("sib1 handshake");
            let (_req, mut respond) = sib1
                .accept()
                .await
                .expect("sib1 stream")
                .expect("valid stream");
            let resp = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("headers");
            let mut send = respond.send_response(resp, false).expect("send headers");
            send.send_data(Bytes::from_static(b"batch-1"), false)
                .expect("send batch 1");
            tokio::select! {
                _ = sib1.accept() => {}
                _ = drop_sib_rx => {}
            }
            drop(send);
            drop(sib1);

            let (sib2_io, _) = listener.accept().await.expect("accept sibling 2");
            let mut sib2 = h2::server::handshake(sib2_io)
                .await
                .expect("sib2 handshake");
            let (_req, mut respond) = sib2
                .accept()
                .await
                .expect("sib2 stream")
                .expect("valid stream");
            let resp = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("headers");
            let mut send = respond.send_response(resp, false).expect("send headers");
            send.send_data(Bytes::from_static(b"batch-2"), false)
                .expect("send batch 2");
            tokio::select! {
                _ = sib2.accept() => {}
                _ = drop_both_rx => {}
            }
            drop(send);
            drop(sib2);
            let _ = primary_stop_tx.send(());
            let _ = primary_task.await;
        }
    });

    let main = super::connect_channel(&url)
        .await
        .expect("primary connects");

    let mut body = subscribe_rpc(&main, "/kv/Stream")
        .await
        .expect("sibling stream opens")
        .into_body();
    let frame = body
        .frame()
        .await
        .expect("first frame")
        .expect("ok frame")
        .into_data()
        .expect("data frame");
    assert_eq!(&frame[..], b"batch-1");

    let _ = drop_sib_tx.send(());
    let err = body
        .frame()
        .await
        .expect("sibling-only drop yields transport error with failover tag")
        .expect_err("original error preserved instead of synthetic grpc-status: 0");
    let status = tonic::Status::from_error(err);
    assert!(is_transport_failure(&status));
    assert_eq!(
        status.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_FAILOVER
        ))
    );
    assert!(main.shared.kv.prefer_primary.load(Ordering::Acquire));

    let failover_resp = subscribe_rpc(&main, "/kv/StreamRetry")
        .await
        .expect("retry routes directly to primary");
    assert_eq!(failover_resp.status(), http::StatusCode::OK);
    assert!(
        primary_paths
            .lock()
            .unwrap()
            .iter()
            .any(|p| p == "/kv/StreamRetry"),
        "next subscribe after sibling failover must run on primary"
    );

    let mut body2 = subscribe_rpc(&main, "/kv/Stream2")
        .await
        .expect("subsequent subscribe uses sibling again")
        .into_body();
    let frame2 = body2
        .frame()
        .await
        .expect("frame 2")
        .expect("ok frame 2")
        .into_data()
        .expect("data frame 2");
    assert_eq!(&frame2[..], b"batch-2");

    let _ = drop_both_tx.send(());
    server.await.expect("server drops both connections");
    let err = body2
        .frame()
        .await
        .expect("stream errors when both sibling and primary die")
        .expect_err("must surface transport failure when primary is also dead");
    let status = tonic::Status::from_error(err);
    assert!(
        is_transport_failure(&status),
        "double failure must remain a transport failure, got {status:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn kv_event_sibling_retires_unresponsive_primary_within_liveness_budget() {
    use http_body_util::BodyExt as _;

    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only blackholed primary peer"
    )]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server)
            .await
            .expect("primary h2 handshake");
        let mut held = Vec::new();
        while let Some(Ok((_req, respond))) = conn.accept().await {
            held.push(respond);
        }
    });

    #[expect(clippy::disallowed_methods, reason = "test-only healthy sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server)
            .await
            .expect("sibling h2 handshake");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let mut send = respond.send_response(resp, false).expect("headers");
        for _ in 0..10 {
            if send.send_data(Bytes::from_static(b"hb"), false).is_err() {
                break;
            }
            tokio::select! {
                _ = conn.accept() => break,
                () = tokio::time::sleep(Duration::from_secs(2)) => {}
            }
        }
    });

    async fn attach(ch: &Channel, io: DuplexStream, sw: u32, cw: u32) {
        let (requests, mut driver) = open(io, sw, cw).await.expect("h2 handshake");
        let pings = driver.ping_pong().expect("pings");
        let end = Arc::new(End::default());
        end.note_rx(true);
        let ended = Arc::clone(&end);
        #[expect(clippy::disallowed_methods, reason = "test-only connection driver")]
        tokio::spawn(async move {
            let _ = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
        });
        *ch.shared.live.lock().unwrap() = Some(Connection { requests, end });
    }

    let refused = testing::refused_endpoint();
    let primary =
        Channel::unconnected(&refused.url, Duration::from_millis(100)).expect("ip-literal primary");
    let sibling = primary.kv_event_sibling();
    attach(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;

    let started = tokio::time::Instant::now();
    let mut sib_body = subscribe_rpc(&primary, "/kv/Stream")
        .await
        .expect("sibling opens")
        .into_body();
    let mut gen_ch = primary.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only primary request, joined below"
    )]
    let gen_fut = tokio::spawn(async move {
        call(
            &mut gen_ch,
            request("/svc/Generate", tonic::body::Body::empty()),
        )
        .await
    });

    assert!(sib_body.frame().await.expect("hb frame").is_ok());

    let p1 = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("probe 1 retires unresponsive primary");
    assert!(is_keep_alive_timeout(&p1));
    assert_eq!(
        p1.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );

    let gen_err = gen_fut
        .await
        .expect("generate task")
        .expect_err("hung Generate on unresponsive primary must fail on retirement");
    let gen_status = tonic::Status::from_error(gen_err);
    assert!(
        is_keep_alive_timeout(&gen_status),
        "expected keep-alive timeout status on retired primary, got {gen_status:?}"
    );

    let p2 = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("probe 2 redial against refused endpoint fails with retired tag");
    assert_eq!(
        p2.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(15),
        "unresponsive primary must be retired within the 15s stale budget, took {elapsed:?}"
    );
    assert!(
        primary.shared.kv.prefer_primary.load(Ordering::Acquire),
        "retiring unrecoverable primary must route next subscribe to primary"
    );

    drop(sib_body);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn kv_event_sibling_heals_transient_primary_stall_without_dropping_sibling() {
    use http_body_util::BodyExt as _;

    let peer = OkPeer::start("127.0.0.1:0").await;
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only blackholed primary conn 1"
    )]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server)
            .await
            .expect("primary h2 handshake");
        let mut held = Vec::new();
        while let Some(Ok((_req, respond))) = conn.accept().await {
            held.push(respond);
        }
    });
    let (stop_sib_tx, mut stop_sib_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only healthy sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server)
            .await
            .expect("sibling h2 handshake");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let mut send = respond.send_response(resp, false).expect("headers");
        for _ in 0..8 {
            if send.send_data(Bytes::from_static(b"hb"), false).is_err() {
                break;
            }
            tokio::select! {
                _ = conn.accept() => break,
                () = tokio::time::sleep(Duration::from_secs(2)) => {}
                _ = &mut stop_sib_rx => break,
            }
        }
    });

    async fn attach(ch: &Channel, io: DuplexStream, sw: u32, cw: u32) {
        let (requests, mut driver) = open(io, sw, cw).await.expect("h2 handshake");
        let pings = driver.ping_pong().expect("pings");
        let end = Arc::new(End::default());
        end.note_rx(true);
        let ended = Arc::clone(&end);
        #[expect(clippy::disallowed_methods, reason = "test-only connection driver")]
        tokio::spawn(async move {
            let _ = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
        });
        *ch.shared.live.lock().unwrap() = Some(Connection { requests, end });
    }

    let mut primary =
        Channel::unconnected(&peer.url, Duration::from_secs(1)).expect("ip-literal primary");
    let sibling = primary.kv_event_sibling();
    attach(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let conn1 = primary.shared.live().expect("conn1 attached");

    let mut sib_body = subscribe_rpc(&primary, "/kv/Stream")
        .await
        .expect("sibling opens")
        .into_body();
    let mut gen_ch = primary.clone();
    let mut gen_fut = Box::pin(call(
        &mut gen_ch,
        request("/svc/Generate", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut gen_fut).is_pending());

    let p1 = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("probe 1 retires stalled conn1");
    assert_eq!(
        p1.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    let gen_err = gen_fut
        .await
        .expect_err("hung Generate on conn1 fails on retirement");
    assert!(is_keep_alive_timeout(&tonic::Status::from_error(gen_err)));
    assert!(sib_body.frame().await.expect("sibling stays open").is_ok());

    tokio::time::resume();
    probe_rpc(&primary, "/kv/Probe")
        .await
        .expect("probe 2 redials OkPeer and heals primary");
    let conn2 = primary.shared.live().expect("primary healed on conn2");
    assert!(!Arc::ptr_eq(&conn1.end, &conn2.end));
    assert!(sibling.shared.live_ready().is_some());
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));
    let resp = call(
        &mut primary,
        request("/svc/Generate", tonic::body::Body::empty()),
    )
    .await
    .expect("primary RPC succeeds on healed conn2");
    assert_eq!(resp.status(), http::StatusCode::OK);

    let _ = stop_sib_tx.send(());
    drop(sib_body);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    let _ = sibling_peer.await;
    peer.stop().await;
}

#[tokio::test]
async fn sibling_post_head_error_preserves_status_and_strips_spoofed_metadata() {
    use http_body_util::BodyExt as _;

    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (reset_tx, reset_rx) = oneshot::channel::<()>();
    let (stop_p_tx, mut stop_p_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only primary peer")]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        loop {
            tokio::select! {
                _ = &mut stop_p_rx => break,
                next = conn.accept() => {
                    let Some(Ok((_req, mut respond))) = next else { break; };
                    let resp = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(super::KV_HDR, super::KV_RETIRED)
                        .body(())
                        .expect("headers");
                    let mut send = respond.send_response(resp, false).expect("send headers");
                    let mut trailers = http::HeaderMap::new();
                    trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                    trailers.insert(
                        super::KV_HDR,
                        http::HeaderValue::from_static(super::KV_FAILOVER),
                    );
                    let _ = send.send_trailers(trailers);
                }
            }
        }
    });

    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let mut send = respond.send_response(resp, false).expect("headers");
        send.send_data(Bytes::from_static(b"batch-1"), false)
            .expect("batch-1");
        tokio::select! {
            _ = conn.accept() => {}
            _ = reset_rx => {}
        }
        send.send_reset(h2::Reason::ENHANCE_YOUR_CALM);
        let _ = conn.accept().await;
    });

    let mut primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;

    let spoofed = call(
        &mut primary,
        request("/svc/Spoof", tonic::body::Body::empty()),
    )
    .await
    .expect("spoof response");
    assert!(spoofed.headers().get(super::KV_HDR).is_none());
    let collected = spoofed.into_body().collect().await.expect("collect");
    assert!(collected
        .trailers()
        .and_then(|t| t.get(super::KV_HDR))
        .is_none());

    let mut body = subscribe_rpc(&primary, "/kv/Stream")
        .await
        .expect("sibling opens")
        .into_body();
    assert!(body.frame().await.expect("batch-1").is_ok());

    let _ = reset_tx.send(());
    let err = body
        .frame()
        .await
        .expect("reset frame")
        .expect_err("ENHANCE_YOUR_CALM must surface error, never grpc-status 0");
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::ResourceExhausted);
    assert!(is_transport_failure(&status));
    assert_eq!(
        status.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_FAILOVER
        ))
    );
    assert!(primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let (s2_client, s2_server) = tokio::io::duplex(64 * 1024);
    let (drop_s2_tx, drop_s2_rx) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only dead sibling peer")]
    let sib2_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s2_server).await.expect("sib2 h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let mut send = respond.send_response(resp, false).expect("headers");
        send.send_data(Bytes::from_static(b"b"), false).expect("b");
        tokio::select! {
            _ = conn.accept() => {}
            _ = drop_s2_rx => {}
        }
        drop(send);
        drop(conn);
    });
    primary
        .shared
        .kv
        .prefer_primary
        .store(false, Ordering::Release);
    *primary.shared.live.lock().unwrap() = None;
    attach_duplex(
        &sibling,
        s2_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let mut body2 = subscribe_rpc(&primary, "/kv/Stream2")
        .await
        .expect("sibling2 opens")
        .into_body();
    assert!(body2.frame().await.expect("b").is_ok());
    let _ = drop_s2_tx.send(());
    let err2 = body2
        .frame()
        .await
        .expect("drop frame")
        .expect_err("double failure returns transport error");
    let status2 = tonic::Status::from_error(err2);
    assert!(is_transport_failure(&status2));
    assert!(status2.metadata().get(super::KV_HDR).is_none());
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let _ = stop_p_tx.send(());
    drop(body);
    drop(body2);
    drop(sibling);
    drop(primary);
    let _ = primary_peer.await;
    let _ = sibling_peer.await;
    let _ = sib2_peer.await;
}

#[tokio::test(start_paused = true)]
async fn primary_probe_ignores_remote_refused_stream_during_quiet_prefill() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (finish_gen_tx, finish_gen_rx) = oneshot::channel::<()>();
    let (stop_sib_tx, mut stop_sib_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only primary peer")]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let Some(Ok((gen_req, mut gen_respond))) = conn.accept().await else {
            return;
        };
        assert_eq!(gen_req.uri().path(), "/svc/Generate");
        let Some(Ok((probe_req, mut probe_respond))) = conn.accept().await else {
            return;
        };
        assert_eq!(probe_req.uri().path(), "/kv/Probe");
        probe_respond.send_reset(h2::Reason::REFUSED_STREAM);
        tokio::select! {
            _ = conn.accept() => {}
            _ = finish_gen_rx => {}
        }
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .header("grpc-status", "0")
            .body(())
            .expect("gen ok");
        let _ = gen_respond.send_response(resp, true);
        let _ = conn.accept().await;
    });

    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        tokio::select! {
            _ = conn.accept() => {}
            _ = &mut stop_sib_rx => {}
        }
    });

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;

    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");
    let mut gen_ch = primary.clone();
    let mut gen_fut = Box::pin(call(
        &mut gen_ch,
        request("/svc/Generate", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut gen_fut).is_pending());

    let err = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("REFUSED_STREAM surfaces error");
    assert_eq!(err.code(), tonic::Code::Unavailable);
    assert!(
        err.metadata().get(super::KV_HDR).is_none(),
        "remote REFUSED_STREAM must not retire primary: {err:?}"
    );
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 stays live").end,
        &conn1_end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let _ = finish_gen_tx.send(());
    let resp = gen_fut.await.expect("quiet prefill completes on conn1");
    assert_eq!(resp.status(), http::StatusCode::OK);

    let _ = stop_sib_tx.send(());
    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    let _ = sibling_peer.await;
}

#[tokio::test]
async fn redial_probe_preserves_replacement_with_progress_and_newer_generation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (probe_seen_tx, probe_seen_rx) = oneshot::channel::<()>();
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only primary server")]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept conn2");
        let mut conn = h2::server::handshake(io).await.expect("conn2 h2");
        let mut held = Vec::new();
        let mut probe_seen_tx = Some(probe_seen_tx);
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                next = conn.accept() => {
                    let Some(Ok((req, mut respond))) = next else { break; };
                    if req.uri().path() == "/kv/Probe" {
                        if let Some(tx) = probe_seen_tx.take() {
                            let _ = tx.send(());
                        }
                        held.push(respond);
                    } else {
                        let resp = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("gen ok");
                        let _ = respond.send_response(resp, true);
                    }
                }
            }
        }
        drop(held);
    });

    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let mut primary =
        Channel::unconnected(&url, Duration::from_millis(120)).expect("ip-literal primary");
    let sibling = primary.kv_event_sibling();
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");
    assert!(primary.shared.live().is_none());

    let p_clone = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only probe task")]
    let probe_task = tokio::spawn(async move { probe_rpc(&p_clone, "/kv/Probe").await });
    probe_seen_rx.await.expect("probe 2 dialed conn2");

    let conn2 = primary.shared.live().expect("conn2 published");
    let gen_resp = call(
        &mut primary,
        request("/svc/Generate", tonic::body::Body::empty()),
    )
    .await
    .expect("Generate runs on conn2 while probe 2 stalls");
    assert_eq!(gen_resp.status(), http::StatusCode::OK);
    assert!(conn2.end.rx_seq.load(Ordering::Acquire) > 0);

    let err = probe_task
        .await
        .expect("probe task")
        .expect_err("stalled probe 2 times out");
    assert!(err.metadata().get(super::KV_HDR).is_none());
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn2 not retired").end,
        &conn2.end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    // Subcase B: probe 2 stalled on conn2 must not retire a newer conn3 published meanwhile.
    let (c3_client, c3_server) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only conn3 peer")]
    let c3_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(c3_server).await.expect("conn3 h2");
        let _ = conn.accept().await;
    });
    *primary.shared.live.lock().unwrap() = None;
    let (p2_started_tx, p2_started_rx) = oneshot::channel::<()>();
    let (stop_c2_tx, stop_c2_rx) = oneshot::channel::<()>();
    let listener2 = TcpListener::bind("127.0.0.1:0").await.expect("bind2");
    let url2 = format!("http://{}", listener2.local_addr().expect("addr2"));
    let primary2 = Channel::unconnected(&url2, Duration::from_millis(120)).expect("primary2");
    let sib2 = primary2.kv_event_sibling();
    let (s2_c, s2_s) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only sib2 peer")]
    let s2_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s2_s).await.expect("sib2 h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });
    #[expect(clippy::disallowed_methods, reason = "test-only stalled conn2")]
    let stalled_c2 = tokio::spawn(async move {
        let (io, _) = listener2.accept().await.expect("accept stalled c2");
        let mut conn = h2::server::handshake(io).await.expect("h2");
        let Some(Ok((_req, respond))) = conn.accept().await else {
            return;
        };
        let _ = p2_started_tx.send(());
        let _ = stop_c2_rx.await;
        drop(respond);
    });
    attach_duplex(
        &sib2,
        s2_c,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib2_body = subscribe_rpc(&primary2, "/kv/Stream").await.expect("sib2");
    let p2_c = primary2.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only probe2 task")]
    let probe2_task = tokio::spawn(async move { probe_rpc(&p2_c, "/kv/Probe").await });
    p2_started_rx.await.expect("probe2 on conn2");

    let conn3_end = attach_duplex(&primary2, c3_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let err2 = probe2_task
        .await
        .expect("probe2 task")
        .expect_err("probe2 times out");
    assert!(err2.metadata().get(super::KV_HDR).is_none());
    assert!(Arc::ptr_eq(
        &primary2.shared.live().expect("conn3 stays live").end,
        &conn3_end,
    ));

    let _ = stop_tx.send(());
    let _ = stop_c2_tx.send(());
    drop(_sib);
    drop(_sib2_body);
    drop(sibling);
    drop(primary);
    drop(sib2);
    drop(primary2);
    server.abort();
    sibling_peer.abort();
    c3_peer.abort();
    s2_peer.abort();
    stalled_c2.abort();
}

#[tokio::test(start_paused = true)]
async fn probe_headers_do_not_count_as_external_rx_progress() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only headers-then-stall peer"
    )]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let mut send = respond.send_response(resp, false).expect("send headers");
        send.send_data(Bytes::from_static(&[0, 0, 0, 0, 9, 1, 2]), false)
            .expect("send partial probe data frame");
        let _ = conn.accept().await;
        drop(send);
    });

    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let end = End::default();
    end.note_rx(false);
    assert_eq!(end.rx_seq.load(Ordering::Acquire), 0);
    end.note_rx(true);
    assert_eq!(end.rx_seq.load(Ordering::Acquire), 1);

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;

    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");
    let before = conn1_end.rx_seq.load(Ordering::Acquire);
    let err = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("probe stalled after headers still retires conn1");
    assert_eq!(
        err.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert_eq!(conn1_end.rx_seq.load(Ordering::Acquire), before);
    assert!(primary.shared.live().is_none());

    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn concurrent_redial_between_probes_keeps_healthy_conn2_and_retires_blackholed_conn2() {
    let make_sib_peer = |s_server: DuplexStream| {
        #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
        tokio::spawn(async move {
            let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
            let Some(Ok((_req, mut respond))) = conn.accept().await else {
                return;
            };
            let resp = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("headers");
            let _send = respond.send_response(resp, false).expect("headers");
            let _ = conn.accept().await;
        })
    };
    let make_blackhole = |p_server: DuplexStream| {
        #[expect(clippy::disallowed_methods, reason = "test-only blackholed peer")]
        tokio::spawn(async move {
            let mut conn = h2::server::handshake(p_server).await.expect("h2");
            let mut held = Vec::new();
            while let Some(Ok((_req, respond))) = conn.accept().await {
                held.push(respond);
            }
        })
    };

    // Case 1: concurrent RPC repopulates healthy streaming conn2 between Probe 1 and Probe 2.
    let (p1_c, p1_s) = tokio::io::duplex(64 * 1024);
    let (p2_c, p2_s) = tokio::io::duplex(64 * 1024);
    let (s1_c, s1_s) = tokio::io::duplex(64 * 1024);
    let (probe2_seen_tx, probe2_seen_rx) = oneshot::channel::<()>();
    let p1_peer = make_blackhole(p1_s);
    let s1_peer = make_sib_peer(s1_s);
    #[expect(clippy::disallowed_methods, reason = "test-only healthy conn2 peer")]
    let p2_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p2_s).await.expect("conn2 h2");
        let mut held = Vec::new();
        let mut seen = Some(probe2_seen_tx);
        while let Some(Ok((req, mut respond))) = conn.accept().await {
            if req.uri().path() == "/kv/Probe" {
                if let Some(tx) = seen.take() {
                    let _ = tx.send(());
                }
                held.push(respond);
            } else {
                let resp = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .header("grpc-status", "0")
                    .body(())
                    .expect("gen ok");
                let _ = respond.send_response(resp, true);
            }
        }
    });

    let mut primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    attach_duplex(&primary, p1_c, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s1_c,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let r1 = probe_rpc(&primary, "/kv/Probe")
        .await
        .expect_err("probe 1 retires blackholed conn1");
    assert_eq!(
        r1.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(primary.shared.live().is_none());
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let conn2_end = attach_duplex(&primary, p2_c, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let p_clone = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only probe 2 task")]
    let probe2_task = tokio::spawn(async move { probe_rpc(&p_clone, "/kv/Probe").await });
    probe2_seen_rx.await.expect("probe 2 sent on conn2");

    let gen_resp = call(
        &mut primary,
        request("/svc/Generate", tonic::body::Body::empty()),
    )
    .await
    .expect("Generate streams on healthy conn2");
    assert_eq!(gen_resp.status(), http::StatusCode::OK);

    let r2 = probe2_task
        .await
        .expect("probe 2 task")
        .expect_err("slow probe 2 times out");
    assert!(
        r2.metadata().get(super::KV_HDR).is_none(),
        "healthy streaming conn2 must not be retired: {r2:?}"
    );
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn2 remains live").end,
        &conn2_end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    // Case 2: concurrent RPC repopulates blackholed conn2 between Probe 1 and Probe 2.
    let (b1_c, b1_s) = tokio::io::duplex(64 * 1024);
    let (b2_c, b2_s) = tokio::io::duplex(64 * 1024);
    let (s2_c, s2_s) = tokio::io::duplex(64 * 1024);
    let b1_peer = make_blackhole(b1_s);
    let b2_peer = make_blackhole(b2_s);
    let s2_peer = make_sib_peer(s2_s);

    let primary2 =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary2");
    let sibling2 = primary2.kv_event_sibling();
    attach_duplex(&primary2, b1_c, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling2,
        s2_c,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib2 = subscribe_rpc(&primary2, "/kv/Stream").await.expect("sib2");

    let e1 = probe_rpc(&primary2, "/kv/Probe")
        .await
        .expect_err("probe 1 retires conn1");
    assert_eq!(
        e1.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(!primary2.shared.kv.prefer_primary.load(Ordering::Acquire));

    attach_duplex(&primary2, b2_c, STREAM_WINDOW, CONNECTION_WINDOW).await;
    let mut gen_ch = primary2.clone();
    let mut gen_fut = Box::pin(call(
        &mut gen_ch,
        request("/svc/Generate", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut gen_fut).is_pending());

    let e2 = probe_rpc(&primary2, "/kv/Probe")
        .await
        .expect_err("probe 2 retires blackholed conn2");
    assert_eq!(
        e2.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(primary2.shared.live().is_none());
    assert!(
        primary2.shared.kv.prefer_primary.load(Ordering::Acquire),
        "2nd consecutive retired probe must set prefer_primary even when s.live was repopulated"
    );
    let gen_err = gen_fut
        .await
        .expect_err("hung Generate on retired conn2 fails");
    assert!(is_keep_alive_timeout(&tonic::Status::from_error(gen_err)));

    drop(_sib);
    drop(_sib2);
    drop(sibling);
    drop(primary);
    drop(sibling2);
    drop(primary2);
    p1_peer.abort();
    p2_peer.abort();
    s1_peer.abort();
    b1_peer.abort();
    b2_peer.abort();
    s2_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn primary_fallback_probe_does_not_retire_on_slow_get_model_info() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only slow primary peer")]
    let peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        tokio::time::sleep(Duration::from_secs(6)).await;
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .header("grpc-status", "0")
            .body(())
            .expect("ok response");
        let _ = respond.send_response(resp, true);
        let _ = conn.accept().await;
    });

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    assert_eq!(sibling.shared.kv.active_streams.load(Ordering::Acquire), 0);
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;

    probe_rpc(&primary, "/kv/Probe")
        .await
        .expect("slow GetModelInfo succeeds without retirement when active_streams == 0");
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 stays live").end,
        &conn1_end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    drop(sibling);
    drop(primary);
    peer.abort();
}

#[tokio::test(start_paused = true)]
async fn primary_probe_does_not_retire_when_queued_behind_max_concurrent_streams() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (gen_seen_tx, gen_seen_rx) = oneshot::channel::<()>();
    let (finish_gen_tx, finish_gen_rx) = oneshot::channel::<()>();
    let (probe_seen_tx, probe_seen_rx) = oneshot::channel::<()>();

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only MAX_CONCURRENT_STREAMS=1 peer"
    )]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::Builder::new()
            .max_concurrent_streams(1)
            .handshake::<_, Bytes>(p_server)
            .await
            .expect("primary h2");
        let Some(Ok((gen_req, mut gen_respond))) = conn.accept().await else {
            return;
        };
        assert_eq!(gen_req.uri().path(), "/svc/Generate");
        let _ = gen_seen_tx.send(());
        tokio::select! {
            _ = finish_gen_rx => {}
            extra = conn.accept() => panic!("MAX_CONCURRENT_STREAMS=1 must block probe while prefill is open, got {extra:?}"),
        }
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .header("grpc-status", "0")
            .body(())
            .expect("gen ok");
        let _ = gen_respond.send_response(resp, true);
        let mut held = Vec::new();
        let mut probe_seen_tx = Some(probe_seen_tx);
        while let Some(Ok((req, respond))) = conn.accept().await {
            if req.uri().path() == "/kv/ProbeAfter" {
                if let Some(tx) = probe_seen_tx.take() {
                    let _ = tx.send(());
                }
                held.push(respond);
            }
        }
        drop(held);
    });
    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let mut gen_ch = primary.clone();
    let body = || tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0, 0, 0, 0, 0]))));
    #[expect(clippy::disallowed_methods, reason = "test-only quiet prefill")]
    let gen_task =
        tokio::spawn(async move { call(&mut gen_ch, request("/svc/Generate", body())).await });
    gen_seen_rx
        .await
        .expect("quiet prefill occupies sole stream slot");

    let ch = primary.clone();
    let queued = primary
        .shared
        .probe(tonic::Request::new(()), move |req| async move {
            let mut ch = ch;
            let (_, ext, ()) = req.into_parts();
            let mut http_req = request("/kv/ProbeQueued", body());
            *http_req.extensions_mut() = ext;
            let _ = call(&mut ch, http_req)
                .await
                .map_err(tonic::Status::from_error)?;
            Ok(())
        })
        .await
        .expect_err("queued probe times out without retiring occupied conn1");
    assert!(queued.metadata().get(super::KV_HDR).is_none());
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 stays live").end,
        &conn1_end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let _ = finish_gen_tx.send(());
    let gen_resp = gen_task
        .await
        .expect("gen task")
        .expect("quiet prefill completes undisturbed");
    assert_eq!(gen_resp.status(), http::StatusCode::OK);

    let p_clone = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only dispatched probe")]
    let dispatched = tokio::spawn(async move { probe_rpc(&p_clone, "/kv/ProbeAfter").await });
    probe_seen_rx
        .await
        .expect("probe dispatched once slot opens");
    let retired = dispatched
        .await
        .expect("probe task")
        .expect_err("unanswered dispatched probe retires conn1");
    assert_eq!(
        retired.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(primary.shared.live().is_none());

    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
}

#[tokio::test]
async fn primary_probe_does_not_retire_on_graceful_remote_goaway() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let connections = Arc::new(AtomicUsize::new(0));
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (first_seen_tx, first_seen_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only GOAWAY peer")]
    tokio::spawn({
        let connections = Arc::clone(&connections);
        async move {
            let mut first_seen_tx = Some(first_seen_tx);
            while let Ok((socket, _)) = listener.accept().await {
                let goaway_on_second = connections.fetch_add(1, Ordering::SeqCst) == 0;
                let mut seen_tx = if goaway_on_second {
                    first_seen_tx.take()
                } else {
                    None
                };
                #[expect(clippy::disallowed_methods, reason = "test-only GOAWAY conn")]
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
                            0x4 if flags & 0x1 == 0 => {
                                write_frame(&mut writer, 0x4, 0x1, 0, &[]).await;
                            }
                            0x6 if flags & 0x1 == 0 => {
                                write_frame(&mut writer, 0x6, 0x1, 0, &payload).await;
                            }
                            0x1 => {
                                opened.push(id);
                                if goaway_on_second && opened.len() == 1 {
                                    if let Some(tx) = seen_tx.take() {
                                        let _ = tx.send(());
                                    }
                                    continue;
                                }
                                if goaway_on_second && opened.len() == 2 {
                                    let mut goaway = opened[0].to_be_bytes().to_vec();
                                    goaway.extend_from_slice(&0u32.to_be_bytes());
                                    write_frame(&mut writer, 0x7, 0, 0, &goaway).await;
                                    write_frame(
                                        &mut writer,
                                        0x1,
                                        0x5,
                                        opened[0],
                                        &trailers_only_ok(),
                                    )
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
    });
    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let mut primary = super::connect_channel(&url).await.expect("connect primary");
    let sibling = primary.kv_event_sibling();
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let mut gen_ch = primary.clone();
    let body = || tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0, 0, 0, 0, 0]))));
    let gen_fut = call(&mut gen_ch, request("/svc/Generate", body()));
    let probe_fut = async {
        first_seen_rx.await.expect("first stream opened on peer");
        probe_rpc(&primary, "/kv/Probe").await
    };
    let (gen_res, probe_res) = tokio::time::timeout(
        Duration::from_secs(10),
        futures::future::join(gen_fut, probe_fut),
    )
    .await
    .expect("both finish on graceful GOAWAY");
    let gen_ok = gen_res.expect("accepted stream below GOAWAY last_stream_id finishes");
    assert_eq!(
        gen_ok.headers().get("grpc-status").map(|v| v.as_bytes()),
        Some(&b"0"[..]),
    );
    let probe_err = probe_res.expect_err("probe above last_stream_id fails with GOAWAY");
    assert!(probe_err.metadata().get(super::KV_HDR).is_none());
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let third = tokio::time::timeout(
        Duration::from_secs(10),
        call(&mut primary, request("/svc/Next", body())),
    )
    .await
    .expect("redial after GOAWAY")
    .expect("fresh conn2 succeeds");
    assert_eq!(third.status(), http::StatusCode::OK);
    assert_eq!(connections.load(Ordering::SeqCst), 2);

    drop(_sib);
    drop(sibling);
    drop(primary);
    sibling_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn prefer_primary_persists_across_refused_and_cancelled_primary_subscribes() {
    let refused = testing::refused_endpoint();
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let sib_subs = Arc::new(AtomicUsize::new(0));
    let sib_subs_srv = Arc::clone(&sib_subs);

    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let mut held = Vec::new();
        while let Some(Ok((_req, mut respond))) = conn.accept().await {
            sib_subs_srv.fetch_add(1, Ordering::SeqCst);
            let resp = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("headers");
            held.push(respond.send_response(resp, false).expect("headers"));
        }
    });

    let primary = Channel::unconnected(&refused.url, Duration::from_secs(1)).expect("primary");
    let sibling = primary.kv_event_sibling();
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Initial")
        .await
        .expect("initial");
    assert_eq!(sib_subs.load(Ordering::SeqCst), 1);

    for _ in 0..2 {
        let e = probe_rpc(&primary, "/kv/Probe").await.expect_err("retired");
        assert_eq!(
            e.metadata().get(super::KV_HDR),
            Some(&tonic::metadata::MetadataValue::from_static(
                super::KV_RETIRED
            ))
        );
    }
    assert!(primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    assert!(subscribe_rpc(&primary, "/kv/Refused").await.is_err());
    assert!(
        primary.shared.kv.prefer_primary.load(Ordering::Acquire),
        "refused primary retry must retain prefer_primary"
    );
    assert_eq!(sib_subs.load(Ordering::SeqCst), 1);

    let gate = primary.shared.dial_gate.lock().await;
    {
        let mut cancelled = Box::pin(subscribe_rpc(&primary, "/kv/Cancelled"));
        assert!(futures::poll!(&mut cancelled).is_pending());
    }
    drop(gate);
    assert!(
        primary.shared.kv.prefer_primary.load(Ordering::Acquire),
        "cancelled primary retry must retain prefer_primary"
    );
    assert_eq!(sib_subs.load(Ordering::SeqCst), 1);

    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let pri_subs = Arc::new(AtomicUsize::new(0));
    let pri_subs_srv = Arc::clone(&pri_subs);
    #[expect(clippy::disallowed_methods, reason = "test-only recovered primary")]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let mut held = Vec::new();
        while let Some(Ok((_req, mut respond))) = conn.accept().await {
            pri_subs_srv.fetch_add(1, Ordering::SeqCst);
            let resp = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("headers");
            held.push(respond.send_response(resp, false).expect("headers"));
        }
    });
    attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;

    let _ok = subscribe_rpc(&primary, "/kv/PrimaryOk")
        .await
        .expect("recovered primary subscribe succeeds");
    assert_eq!(pri_subs.load(Ordering::SeqCst), 1);
    assert_eq!(sib_subs.load(Ordering::SeqCst), 1);
    assert!(
        !primary.shared.kv.prefer_primary.load(Ordering::Acquire),
        "verified primary subscribe clears prefer_primary"
    );

    let _back = subscribe_rpc(&primary, "/kv/BackToSib")
        .await
        .expect("subsequent subscribe uses sibling again");
    assert_eq!(sib_subs.load(Ordering::SeqCst), 2);

    drop(_sib);
    drop(_ok);
    drop(_back);
    drop(sibling);
    drop(primary);
    sibling_peer.abort();
    primary_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn concurrent_probes_do_not_clear_rx_progress() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (a_seen_tx, a_seen_rx) = oneshot::channel::<()>();
    let (b_seen_tx, b_seen_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only primary peer")]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let mut held = Vec::new();
        let mut a_tx = Some(a_seen_tx);
        let mut b_tx = Some(b_seen_tx);
        while let Some(Ok((req, mut respond))) = conn.accept().await {
            match req.uri().path() {
                "/kv/ProbeA" => {
                    if let Some(tx) = a_tx.take() {
                        let _ = tx.send(());
                    }
                    held.push(respond);
                }
                "/kv/ProbeB" => {
                    if let Some(tx) = b_tx.take() {
                        let _ = tx.send(());
                    }
                    held.push(respond);
                }
                _ => {
                    let resp = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header("grpc-status", "0")
                        .body(())
                        .expect("gen ok");
                    let _ = respond.send_response(resp, true);
                }
            }
        }
    });
    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let mut primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let pa_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only probe A task")]
    let probe_a = tokio::spawn(async move { probe_rpc(&pa_ch, "/kv/ProbeA").await });
    a_seen_rx.await.expect("probe A sent");

    let gen_resp = call(
        &mut primary,
        request("/svc/Generate", tonic::body::Body::empty()),
    )
    .await
    .expect("Generate advances rx_seq");
    assert_eq!(gen_resp.status(), http::StatusCode::OK);

    tokio::time::sleep(Duration::from_secs(1)).await;
    let pb_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only probe B task")]
    let probe_b = tokio::spawn(async move { probe_rpc(&pb_ch, "/kv/ProbeB").await });
    b_seen_rx.await.expect("probe B sent");

    let err_a = probe_a
        .await
        .expect("probe A task")
        .expect_err("probe A times out at t=4s");
    assert!(
        err_a.metadata().get(super::KV_HDR).is_none(),
        "concurrent probe B must not clear probe A's observed rx_seq progress: {err_a:?}"
    );
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 kept live at t=4s").end,
        &conn1_end,
    ));

    let err_b = probe_b
        .await
        .expect("probe B task")
        .expect_err("probe B sees no rx during its own 4s window and retires conn1 at t=5s");
    assert_eq!(
        err_b.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(primary.shared.live().is_none());

    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn concurrent_successful_probe_prevents_stalled_probe_from_retiring_primary() {
    let (p_client, p_server) = tokio::io::duplex(64 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (stalled_seen_tx, stalled_seen_rx) = oneshot::channel::<()>();
    let (partial_seen_tx, partial_seen_rx) = oneshot::channel::<()>();
    let (stalled2_seen_tx, stalled2_seen_rx) = oneshot::channel::<()>();

    #[expect(clippy::disallowed_methods, reason = "test-only primary peer")]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(p_server).await.expect("primary h2");
        let mut held = Vec::new();
        let mut held_sends = Vec::new();
        let mut s1 = Some(stalled_seen_tx);
        let mut p1 = Some(partial_seen_tx);
        let mut s2 = Some(stalled2_seen_tx);
        while let Some(Ok((req, mut respond))) = conn.accept().await {
            match req.uri().path() {
                "/kv/ProbeStalled" => {
                    if let Some(tx) = s1.take() {
                        let _ = tx.send(());
                    }
                    held.push(respond);
                }
                "/kv/ProbeOk" => {
                    let resp = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("ok head");
                    let mut send = respond.send_response(resp, false).expect("send head");
                    send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                        .expect("send body");
                    let mut trailers = http::HeaderMap::new();
                    trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                    let _ = send.send_trailers(trailers);
                }
                "/kv/ProbePartial" => {
                    let resp = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .body(())
                        .expect("partial head");
                    let mut send = respond.send_response(resp, false).expect("send head");
                    send.send_data(Bytes::from_static(&[0, 0, 0, 0, 9, 1, 2]), false)
                        .expect("partial data");
                    if let Some(tx) = p1.take() {
                        let _ = tx.send(());
                    }
                    held_sends.push(send);
                }
                "/kv/ProbeStalled2" => {
                    if let Some(tx) = s2.take() {
                        let _ = tx.send(());
                    }
                    held.push(respond);
                }
                other => panic!("unexpected path: {other}"),
            }
        }
        drop(held_sends);
        drop(held);
    });
    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let pa_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only stalled probe")]
    let probe_a = tokio::spawn(async move { probe_rpc(&pa_ch, "/kv/ProbeStalled").await });
    stalled_seen_rx.await.expect("probe A sent");

    let seq_before = conn1_end.rx_seq.load(Ordering::Acquire);
    probe_rpc(&primary, "/kv/ProbeOk")
        .await
        .expect("concurrent GetModelInfo succeeds");
    assert!(
        conn1_end.rx_seq.load(Ordering::Acquire) > seq_before,
        "completed probe response must advance rx_seq on its connection generation"
    );

    let err_a = probe_a
        .await
        .expect("probe A task")
        .expect_err("probe A times out");
    assert!(
        err_a.metadata().get(super::KV_HDR).is_none(),
        "successful concurrent probe must keep stalled probe from retiring primary: {err_a:?}"
    );
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 stays live").end,
        &conn1_end,
    ));

    let seq_after_ok = conn1_end.rx_seq.load(Ordering::Acquire);
    let pc_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only partial probe")]
    let probe_c = tokio::spawn(async move { probe_rpc(&pc_ch, "/kv/ProbePartial").await });
    partial_seen_rx.await.expect("partial probe sent");
    assert_eq!(
        conn1_end.rx_seq.load(Ordering::Acquire),
        seq_after_ok,
        "partial probe DATA must stay excluded from rx_seq"
    );

    let pd_ch = primary.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only stalled probe 2")]
    let probe_d = tokio::spawn(async move { probe_rpc(&pd_ch, "/kv/ProbeStalled2").await });
    stalled2_seen_rx.await.expect("probe D sent");

    let err_c = probe_c
        .await
        .expect("probe C task")
        .expect_err("partial probe times out");
    let err_d = probe_d
        .await
        .expect("probe D task")
        .expect_err("stalled probe 2 finishes");
    assert!(
        err_c.metadata().get(super::KV_HDR)
            == Some(&tonic::metadata::MetadataValue::from_static(
                super::KV_RETIRED
            ))
            || err_d.metadata().get(super::KV_HDR)
                == Some(&tonic::metadata::MetadataValue::from_static(
                    super::KV_RETIRED
                )),
        "partial probe frames must not stop retirement: c={err_c:?}, d={err_d:?}"
    );
    assert!(primary.shared.live().is_none());

    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
}

#[tokio::test(start_paused = true)]
async fn primary_probe_does_not_retire_when_blocked_on_h2_data_send_window() {
    let (p_client, p_server) = tokio::io::duplex(256 * 1024);
    let (s_client, s_server) = tokio::io::duplex(64 * 1024);
    let (gen_full_tx, gen_full_rx) = oneshot::channel::<()>();
    let (probe_headers_tx, probe_headers_rx) = oneshot::channel::<()>();
    let (release_gen_tx, release_gen_rx) = oneshot::channel::<()>();
    let (probe2_data_tx, probe2_data_rx) = oneshot::channel::<()>();
    let probe1_got_data = Arc::new(AtomicBool::new(false));
    let probe1_flag = Arc::clone(&probe1_got_data);

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only flow-control-exhausted peer"
    )]
    let primary_peer = tokio::spawn(async move {
        let mut conn = h2::server::Builder::new()
            .initial_connection_window_size(65_535)
            .initial_window_size(65_535)
            .handshake::<_, Bytes>(p_server)
            .await
            .expect("primary h2");
        let mut gen_full_tx = Some(gen_full_tx);
        let mut release_gen_rx = Some(release_gen_rx);
        let mut probe_headers_tx = Some(probe_headers_tx);
        let mut probe2_data_tx = Some(probe2_data_tx);
        let mut tasks = Vec::new();
        while let Some(Ok((req, mut respond))) = conn.accept().await {
            match req.uri().path() {
                "/svc/Generate" => {
                    let full_tx = gen_full_tx.take().expect("one Generate");
                    let rel_rx = release_gen_rx.take().expect("one release");
                    #[expect(clippy::disallowed_methods, reason = "test-only Generate stream")]
                    tasks.push(tokio::spawn(async move {
                        let mut body = req.into_body();
                        let mut received = 0usize;
                        while received < 65_535 {
                            let chunk = body.data().await.expect("gen chunk").expect("valid chunk");
                            received += chunk.len();
                        }
                        let _ = full_tx.send(());
                        let _ = rel_rx.await;
                        body.flow_control()
                            .release_capacity(received)
                            .expect("release connection window");
                        let gen_ok = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("gen ok");
                        let _ = respond.send_response(gen_ok, true);
                    }));
                }
                "/kv/ProbeBlocked" => {
                    if let Some(tx) = probe_headers_tx.take() {
                        let _ = tx.send(());
                    }
                    let flag = Arc::clone(&probe1_flag);
                    #[expect(clippy::disallowed_methods, reason = "test-only ProbeBlocked stream")]
                    tasks.push(tokio::spawn(async move {
                        let mut body = req.into_body();
                        let _keep = respond;
                        if let Some(Ok(bytes)) = body.data().await {
                            if !bytes.is_empty() {
                                flag.store(true, Ordering::SeqCst);
                            }
                        }
                    }));
                }
                "/kv/ProbeSent" => {
                    let tx = probe2_data_tx.take();
                    #[expect(clippy::disallowed_methods, reason = "test-only ProbeSent stream")]
                    tasks.push(tokio::spawn(async move {
                        let mut body = req.into_body();
                        let _keep = respond;
                        if let Some(Ok(bytes)) = body.data().await {
                            assert_eq!(bytes.len(), 5);
                            if let Some(tx) = tx {
                                let _ = tx.send(());
                            }
                        }
                        std::future::pending::<()>().await;
                    }));
                }
                other => panic!("unexpected path: {other}"),
            }
        }
        for t in tasks {
            t.abort();
        }
    });
    #[expect(clippy::disallowed_methods, reason = "test-only sibling peer")]
    let sibling_peer = tokio::spawn(async move {
        let mut conn = h2::server::handshake(s_server).await.expect("sibling h2");
        let Some(Ok((_req, mut respond))) = conn.accept().await else {
            return;
        };
        let resp = http::Response::builder()
            .status(200)
            .header("content-type", "application/grpc")
            .body(())
            .expect("headers");
        let _send = respond.send_response(resp, false).expect("headers");
        let _ = conn.accept().await;
    });

    let primary =
        Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("ip primary");
    let sibling = primary.kv_event_sibling();
    let conn1_end = attach_duplex(&primary, p_client, STREAM_WINDOW, CONNECTION_WINDOW).await;
    attach_duplex(
        &sibling,
        s_client,
        KV_EVENT_STREAM_WINDOW,
        KV_EVENT_CONNECTION_WINDOW,
    )
    .await;
    let _sib = subscribe_rpc(&primary, "/kv/Stream").await.expect("sib");

    let mut gen_ch = primary.clone();
    let big_body = tonic::body::Body::new(OneFrame(Some(Bytes::from(vec![0u8; 65_535]))));
    #[expect(clippy::disallowed_methods, reason = "test-only Generate task")]
    let gen_task =
        tokio::spawn(async move { call(&mut gen_ch, request("/svc/Generate", big_body)).await });
    gen_full_rx
        .await
        .expect("Generate exhausted 65535-byte connection send window");

    let send_5byte_probe = |path: &'static str| {
        let ch = primary.clone();
        let call_ch = primary.clone();
        async move {
            ch.shared
                .probe(tonic::Request::new(()), move |req| async move {
                    let mut ch = call_ch;
                    let (_, ext, ()) = req.into_parts();
                    let body = tonic::body::Body::new(OneFrame(Some(Bytes::from_static(&[0; 5]))));
                    let mut http_req = request(path, body);
                    *http_req.extensions_mut() = ext;
                    let _ = call(&mut ch, http_req)
                        .await
                        .map_err(tonic::Status::from_error)?;
                    Ok(())
                })
                .await
        }
    };

    let (probe1_res, headers_seen) =
        tokio::join!(send_5byte_probe("/kv/ProbeBlocked"), probe_headers_rx);
    headers_seen.expect("probe1 HEADERS reached peer while DATA was window-blocked");
    assert!(
        !probe1_got_data.load(Ordering::SeqCst),
        "blocked DATA window must hold probe1 body until flow-control credit is available"
    );
    let err1 = probe1_res.expect_err("window-blocked probe times out");
    assert!(
        err1.metadata().get(super::KV_HDR).is_none(),
        "probe without DATA flow-control credit must not retire primary: {err1:?}"
    );
    assert!(Arc::ptr_eq(
        &primary.shared.live().expect("conn1 stays live").end,
        &conn1_end,
    ));
    assert!(!primary.shared.kv.prefer_primary.load(Ordering::Acquire));

    let _ = release_gen_tx.send(());
    let gen_resp = gen_task
        .await
        .expect("gen task")
        .expect("quiet Generate completes undisturbed");
    assert_eq!(gen_resp.status(), http::StatusCode::OK);

    let (probe2_res, data_seen) = tokio::join!(send_5byte_probe("/kv/ProbeSent"), probe2_data_rx);
    data_seen.expect("probe2 DATA reached peer once send window opened");
    let err2 = probe2_res.expect_err("unanswered dispatched probe retires conn1");
    assert_eq!(
        err2.metadata().get(super::KV_HDR),
        Some(&tonic::metadata::MetadataValue::from_static(
            super::KV_RETIRED
        ))
    );
    assert!(primary.shared.live().is_none());

    drop(_sib);
    drop(sibling);
    drop(primary);
    primary_peer.abort();
    sibling_peer.abort();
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
