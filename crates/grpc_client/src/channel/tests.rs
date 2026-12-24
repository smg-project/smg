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
use smg_worker::worker::{EngineDial, TransportState};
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
        drive, open, spent_clock_waker, End, CLOCK_POLLS, CONNECTION_WINDOW, KEEPALIVE_INTERVAL,
        KEEPALIVE_TIMEOUT, STREAM_WINDOW,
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
        .expect("the test channel's connection lock") = Some(super::connection::Connection {
        requests,
        end,
        pinned: super::connection::current_thread_runtime_id(),
    });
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

    async fn wait_for_connections(&self, expected: usize, context: &str) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while self.connections() < expected {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect(context);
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

async fn attach_duplex(ch: &Channel, io: DuplexStream, sw: u32, cw: u32) -> Arc<End> {
    let (requests, mut driver) = open(io, sw, cw).await.expect("h2 handshake");
    let pings = driver.ping_pong().expect("pings");
    let end = Arc::new(End::default());
    let ended = Arc::clone(&end);
    #[expect(clippy::disallowed_methods, reason = "test-only connection driver")]
    tokio::spawn(async move {
        let _ = drive(driver, pings, KEEPALIVE_INTERVAL, KEEPALIVE_TIMEOUT, &ended).await;
    });
    *ch.shared.live.lock().unwrap() = Some(super::connection::Connection {
        requests,
        end: Arc::clone(&end),
        pinned: super::connection::current_thread_runtime_id(),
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
    let held = ch.shared.dial.lock().await;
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
            .slots
            .lock()
            .unwrap()
            .push(Arc::new(channel.shared.spawn_dial(rt)));
    });
    drop(rt1);

    assert!(channel
        .shared
        .slots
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
    assert!(channel.shared.slots.lock().unwrap().is_empty());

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
            .slots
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
            .slots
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
    let held = rt1.block_on(Arc::clone(&gated.shared.dial).lock_owned());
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
            .slots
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
            .slots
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
    assert!(channel.shared.slots.lock().unwrap().is_empty());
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
    let held = Arc::clone(&channel.shared.dial).lock_owned().await;

    let mut ch1 = channel.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    let slot1 = Arc::clone(
        channel
            .shared
            .slots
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
        .slots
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
        let held = ch_after.shared.dial.lock().await;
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
    let held = rt1.block_on(Arc::clone(&ch_waiting.shared.dial).lock_owned());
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

    let held = channel.shared.dial.lock().await;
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

    let (res_a, res_b) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(caller_a, caller_b)
    })
    .await
    .expect("concurrent callers must finish within connect timeout");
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
    let held_forever = Arc::clone(&stalled.shared.dial).lock_owned().await;
    let started_stalled = tokio::time::Instant::now();
    let mut s_a = stalled.clone();
    let mut s_b = stalled.clone();
    let (err_a, err_b) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(
            call(&mut s_a, request("/health", tonic::body::Body::empty())),
            call(&mut s_b, request("/health", tonic::body::Body::empty())),
        )
    })
    .await
    .expect("stalled callers must evict at evict_at");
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
    let held = channel.shared.dial.lock().await;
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
    let held = channel.shared.dial.lock().await;
    let mut ch_waiter = channel.clone();
    let mut waiter = Box::pin(call(
        &mut ch_waiter,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut waiter).is_pending());

    let evicted = channel
        .shared
        .slots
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
    peer.wait_for_connections(1, "peer accepts evicted dial")
        .await;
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
    let held = Arc::clone(&channel.shared.dial).lock_owned().await;
    let mut ch = channel.clone();
    let mut pending = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut pending).is_pending());
    let slot = Arc::clone(
        channel
            .shared
            .slots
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
    let held = channel.shared.dial.lock().await;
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
    let held = Arc::clone(&channel.shared.dial).lock_owned().await;
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller).is_pending());

    let slot1 = Arc::clone(
        channel
            .shared
            .slots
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
            .slots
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
        Some(io::ErrorKind::Interrupted),
        "{status:?}"
    );
    assert!(!has_connect_error_in(&status), "{status:?}");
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
    let held = channel.shared.dial.lock().await;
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
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());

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
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 3);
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
    assert!(channel.shared.slots.lock().unwrap().is_empty());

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
    let held = channel.shared.dial.lock().await;
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut caller).is_pending());
    let slot = Arc::clone(
        channel
            .shared
            .slots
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
    assert!(channel.shared.slots.lock().unwrap().is_empty());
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
            let mut current = super::unpoison(&shared.slots);
            if let Some(pos) = current.iter().position(|entry| entry.id == 1) {
                current.swap_remove(pos);
                let err = super::DialFailure::timed_out(&"127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT);
                let _ = tx.send(Some(Err(Arc::new(tonic::ConnectError(err.into())))));
            }
        }
    });
    let dial_deadline = tokio::time::Instant::now() + DEFAULT_CONNECT_TIMEOUT;
    let slot = Arc::new(super::DialSlot {
        id: 1,
        live_gen: 0,
        dial_deadline,
        evict_at: dial_deadline,
        rx,
        task,
        pinned: super::connection::current_thread_runtime_id(),
        runtime: tokio::runtime::Handle::current().id(),
        timed_out: AtomicBool::new(false),
    });
    channel.shared.slots.lock().unwrap().push(Arc::clone(&slot));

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

    let held_a = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_a);
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel.shared.live().is_none()
                || !channel.shared.slots.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a publishes conn_a");
    });
    let conn_a = channel.shared.live().expect("conn_a live");

    let held_b = rt_b.block_on(Arc::clone(&channel.shared.dial).lock_owned());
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
                || !channel.shared.slots.lock().unwrap().is_empty()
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
        Some(io::ErrorKind::Interrupted),
        "{status:?}"
    );
    assert!(!has_connect_error_in(&status), "{status:?}");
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

#[test]
fn migrated_waiter_returning_to_original_runtime_reuses_retained_connection() {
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

    let channel =
        Channel::unconnected(&peer.url, DEFAULT_CONNECT_TIMEOUT).expect("unconnected channel");
    let mut ch = channel.clone();
    let mut caller = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    let held_a = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_a);
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel.shared.live().is_none()
                || !channel.shared.slots.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a publishes conn_a");
    });
    let conn_a_end = Arc::clone(&channel.shared.live().expect("conn_a live").end);

    let held_b = rt_b.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_b);
    rt_b.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel
                .shared
                .live()
                .is_none_or(|c| Arc::ptr_eq(&c.end, &conn_a_end))
                || !channel.shared.slots.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_b publishes conn_b");
    });
    let conn_b = channel.shared.live().expect("conn_b live");
    assert!(!Arc::ptr_eq(&conn_a_end, &conn_b.end));

    let resp = rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), caller)
            .await
            .expect("rt_a completes")
            .expect("rt_a -> rt_b -> rt_a reuses retained rt_a connection after rt_b replaced live")
    });
    assert_eq!(resp.status(), http::StatusCode::OK);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    rt_peer.block_on(peer.wait_for_connections(2, "peer accepted both rt_a and rt_b dials"));
    assert_eq!(peer.connections(), 2);
    assert_eq!(peer.requests.load(Ordering::SeqCst), 1);
    assert!(Arc::ptr_eq(
        &channel.shared.live().expect("conn_b remains live").end,
        &conn_b.end,
    ));

    drop(conn_b);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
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

    let held_a = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    rt_a.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    drop(held_a);
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while channel.shared.live().is_none()
                || !channel.shared.slots.lock().unwrap().is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a publishes conn_a");
    });

    let held_b = rt_b.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    rt_b.block_on(async {
        assert!(futures::poll!(&mut caller).is_pending());
    });
    let slot_b = Arc::clone(
        channel
            .shared
            .slots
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
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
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
        .slots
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
        let slots = channel.shared.slots.lock().unwrap();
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
    let held_gated = rt_a.block_on(Arc::clone(&gated.shared.dial).lock_owned());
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
    let held = channel.shared.dial.lock().await;

    let mut ch1 = channel.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);
    drop(first);
    drop(ch1);

    tokio::time::advance(connect_timeout).await;

    let mut ch2 = channel.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let active_ids: Vec<u64> = channel
        .shared
        .slots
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
    for _ in 0..1024 {
        if channel.shared.slots.lock().unwrap().is_empty() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        channel.shared.slots.lock().unwrap().is_empty(),
        "both slots drain"
    );
    assert_eq!(peer.connections(), 1);
    peer.stop().await;

    let grace_channel =
        Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("grace channel");
    let held_grace = grace_channel.shared.dial.lock().await;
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
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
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
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 2);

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
    let held_gated = rt_a.block_on(Arc::clone(&gated.shared.dial).lock_owned());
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
    assert_eq!(io_error_kind_in(&status), Some(io::ErrorKind::Interrupted));
    assert!(!has_connect_error_in(&status));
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
            live_gen: 0,
            dial_deadline,
            evict_at: dial_deadline + super::DIAL_SLOT_GRACE,
            rx,
            task,
            pinned: super::connection::current_thread_runtime_id(),
            runtime: tokio::runtime::Handle::current().id(),
            timed_out: AtomicBool::new(false),
        })
    });
    channel.shared.dials.store(1, Ordering::Release);
    channel
        .shared
        .slots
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
            .slots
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

#[cfg(feature = "test-util")]
#[tokio::test(start_paused = true)]
async fn expired_single_flight_slot_never_invokes_one_shot_connector() {
    let invocations = Arc::new(AtomicUsize::new(0));
    let channel = Channel::from_connector({
        let invocations = Arc::clone(&invocations);
        move || {
            invocations.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Err::<DuplexStream, _>(io::Error::new(
                io::ErrorKind::NotConnected,
                "should not be invoked",
            )))
        }
    });
    let held = channel.shared.dial.lock().await;
    let mut ch = channel.clone();
    let mut expired = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut expired).is_pending());

    tokio::time::advance(DEFAULT_CONNECT_TIMEOUT + Duration::from_millis(10)).await;
    drop(held);

    let err = expired.await.expect_err("expired slot must time out");
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(io_error_kind_in(&status), Some(io::ErrorKind::TimedOut));
    assert_eq!(invocations.load(Ordering::SeqCst), 0);

    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only one-shot peer")]
    let peer_task = tokio::spawn(serve_grpc_ok(server_io, |_| {}));
    let one_shot = Arc::new(Mutex::new(Some(client_io)));
    let one_shot_invocations = Arc::new(AtomicUsize::new(0));
    let one_shot_channel = Channel::from_connector({
        let one_shot = Arc::clone(&one_shot);
        let invocations = Arc::clone(&one_shot_invocations);
        move || {
            invocations.fetch_add(1, Ordering::SeqCst);
            let io = one_shot.lock().unwrap().take();
            std::future::ready(
                io.ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "stream consumed")),
            )
        }
    });
    let held2 = one_shot_channel.shared.dial.lock().await;
    let mut ch1 = one_shot_channel.clone();
    let mut stale = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut stale).is_pending());
    drop(stale);
    drop(ch1);

    tokio::time::advance(DEFAULT_CONNECT_TIMEOUT + Duration::from_millis(10)).await;
    let mut ch2 = one_shot_channel.clone();
    let mut replacement = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut replacement).is_pending());
    assert_eq!(one_shot_channel.shared.dials.load(Ordering::Acquire), 2);
    drop(held2);

    let resp = tokio::time::timeout(Duration::from_secs(5), replacement)
        .await
        .expect("replacement completes")
        .expect("replacement receives preserved one-shot stream");
    assert_eq!(resp.status(), http::StatusCode::OK);
    for _ in 0..1024 {
        if one_shot_channel.shared.slots.lock().unwrap().is_empty() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        one_shot_channel.shared.slots.lock().unwrap().is_empty(),
        "one-shot slots drain"
    );
    assert_eq!(one_shot_invocations.load(Ordering::SeqCst), 1);
    drop(ch2);
    drop(one_shot_channel);
    peer_task.abort();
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

fn has_connect_error_in(status: &tonic::Status) -> bool {
    std::iter::successors(std::error::Error::source(status), |e| e.source())
        .any(|e| e.is::<tonic::ConnectError>())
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

    ch.shared
        .notify(Some(&dead_end), TransportState::Connected, 0);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "delayed Connected for a closed/failed connection must not undo Failed"
    );
    ch.shared.notify(Some(&dead_end), TransportState::Failed, 0);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "duplicate Failed for the same live connection must fire once"
    );
    let stale_end = Arc::new(End::default());
    ch.shared
        .notify(Some(&stale_end), TransportState::Connected, 0);
    ch.shared
        .notify(Some(&stale_end), TransportState::Failed, 0);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "notifications for non-live connections must be ignored"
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

#[tokio::test(start_paused = true)]
async fn transport_hook_overlapping_grace_window_dial_failure_preserves_newer_live_connection() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let connect_timeout = Duration::from_millis(300);
    let ch = Channel::unconnected_with(&peer.url, connect_timeout, &dial).expect("channel");

    let live_gen_1 = *ch.shared.published.borrow();
    let deadline_1 = crate::RequestDeadline::after(connect_timeout);
    let dial_deadline_1 = deadline_1.at();
    let (tx1, rx1) = watch::channel(None);
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let shared1 = Arc::clone(&ch.shared);
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only overlapping grace-window dial slot"
    )]
    let slot1_task = tokio::spawn(async move {
        let _ = release_rx.await;
        let outcome = super::connection::connect(
            &shared1.origin,
            deadline_1,
            None,
            Some(Arc::downgrade(&shared1)),
        )
        .await;
        shared1.finish_dial(1, outcome, &tx1);
    });
    ch.shared.dials.store(1, Ordering::Release);
    ch.shared
        .slots
        .lock()
        .unwrap()
        .push(Arc::new(super::DialSlot {
            id: 1,
            live_gen: live_gen_1,
            dial_deadline: dial_deadline_1,
            evict_at: dial_deadline_1 + super::DIAL_SLOT_GRACE,
            rx: rx1.clone(),
            task: slot1_task,
            pinned: super::connection::current_thread_runtime_id(),
            runtime: tokio::runtime::Handle::current().id(),
            timed_out: AtomicBool::new(false),
        }));

    tokio::time::advance(Duration::from_millis(310)).await;

    let mut ch2 = ch.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(ch.shared.dials.load(Ordering::Acquire), 2);
    let active_ids = || -> Vec<u64> {
        ch.shared
            .slots
            .lock()
            .unwrap()
            .iter()
            .map(|s| s.id)
            .collect()
    };
    assert_eq!(active_ids(), vec![1, 2]);

    let health = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .expect("slot 2 completes")
        .expect("slot 2 connects during slot 1 grace window");
    assert_eq!(health.status(), http::StatusCode::OK);
    assert_eq!(active_ids(), vec![1]);
    let conn_2 = ch.shared.live().expect("slot 2 published live connection");
    assert_eq!(
        conn_2.end.confirm_gen.load(Ordering::Acquire) & 1,
        0,
        "/health must leave conn_2 unconfirmed before slot 1 fails"
    );
    assert!(events.lock().expect("events").is_empty());

    let _ = release_tx.send(());
    for _ in 0..1024 {
        if ch.shared.slots.lock().unwrap().is_empty() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(ch.shared.slots.lock().unwrap().is_empty(), "slot 1 drains");
    assert!(
        matches!(rx1.borrow().as_ref(), Some(Err(_))),
        "slot 1 must finish with its timeout failure after conn_2 published"
    );
    assert!(
        events.lock().expect("events").is_empty(),
        "stale overlapping dial failure must not emit Failed while conn_2 is ready"
    );
    assert_eq!(
        conn_2.end.confirm_gen.load(Ordering::Acquire),
        0,
        "stale overlapping dial failure must not poison conn_2 confirmation"
    );

    let resp = call(&mut ch2, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("business RPC reuses conn_2");
    drain_recv_body(resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Connected],
        "conn_2 must confirm cleanly with no spurious Failed event"
    );
    assert_eq!(peer.connections(), 1);
    assert!(Arc::ptr_eq(
        &ch.shared.live().expect("conn_2 stays live").end,
        &conn_2.end,
    ));

    drop(conn_2);
    drop(ch2);
    drop(ch);
    peer.stop().await;
}

#[tokio::test(start_paused = true)]
async fn transport_hook_stalled_slot_eviction_reports_failed_once_across_concurrent_waiters() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let connect_timeout = Duration::from_millis(300);
    let stalled =
        Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial).expect("channel");
    let held = Arc::clone(&stalled.shared.dial).lock_owned().await;
    let started = tokio::time::Instant::now();
    let mut s_a = stalled.clone();
    let mut s_b = stalled.clone();
    let mut s_c = stalled.clone();
    let (err_a, err_b, err_c) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(
            call(&mut s_a, request("/health", tonic::body::Body::empty())),
            call(&mut s_b, request("/health", tonic::body::Body::empty())),
            call(&mut s_c, request("/health", tonic::body::Body::empty())),
        )
    })
    .await
    .expect("concurrent waiters on stalled slot must complete at evict_at");
    assert_eq!(started.elapsed(), connect_timeout + super::DIAL_SLOT_GRACE);
    for res in [err_a, err_b, err_c] {
        let status =
            tonic::Status::from_error(res.expect_err("stalled slot times out at evict_at"));
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("no connection within 300ms")
        );
    }
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "evicting one stalled slot must notify TransportState::Failed once across all waiters"
    );
    drop(stalled);
    drop(s_a);
    drop(s_b);
    drop(s_c);
    drop(held);
}

#[test]
fn multi_thread_eviction_and_late_publication_never_deadlock() {
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .expect("multi-thread runtime");
        rt.block_on(async {
            #[cfg(feature = "test-util")]
            for _ in 0..4 {
                let (in_hook_tx, in_hook_rx) = mpsc::channel::<()>();
                let (release_tx, release_rx) = mpsc::channel::<()>();
                let release_rx = Arc::new(Mutex::new(release_rx));
                let slow_hook =
                    EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
                        if state == TransportState::Failed {
                            let _ = in_hook_tx.send(());
                            let _ = release_rx
                                .lock()
                                .expect("release_rx")
                                .recv_timeout(Duration::from_secs(5));
                        }
                    })));
                let mut ch = Channel::unconnected_with(
                    "http://127.0.0.1:1",
                    DEFAULT_CONNECT_TIMEOUT,
                    &slow_hook,
                )
                .expect("channel");
                // The dial opens no socket: it is refused when this test says so.
                let (fail_tx, fail_rx) = watch::channel(false);
                Arc::get_mut(&mut ch.shared)
                    .expect("no clone yet")
                    .custom_dial = Some(Arc::new(move |_, _| {
                    let mut fail_rx = fail_rx.clone();
                    Box::pin(async move {
                        let _ = fail_rx.wait_for(|fail| *fail).await;
                        Err(io::Error::new(io::ErrorKind::ConnectionRefused, "refused").into())
                    })
                }));
                let mut futs = Vec::new();
                for _ in 0..4 {
                    let mut clone = ch.clone();
                    let mut fut = Box::pin(async move {
                        call(&mut clone, request("/health", tonic::body::Body::empty())).await
                    });
                    assert!(futures::poll!(&mut fut).is_pending());
                    futs.push(fut);
                }
                assert_eq!(ch.shared.dials.load(Ordering::Acquire), 1);
                let mut handles = Vec::new();
                for fut in futs {
                    #[expect(clippy::disallowed_methods, reason = "test-only concurrent caller")]
                    handles.push(tokio::spawn(fut));
                }
                let _ = fail_tx.send(true);
                tokio::task::spawn_blocking(move || {
                    in_hook_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("dial task entered Failed hook");
                })
                .await
                .expect("hook wait task joined");
                assert_eq!(
                    ch.shared.dials.load(Ordering::Acquire),
                    1,
                    "no waiter dials again while the hook runs"
                );
                drop(release_tx);
                for handle in handles {
                    let err = tokio::time::timeout(Duration::from_secs(2), handle)
                        .await
                        .expect("waiter completed promptly after hook released")
                        .expect("waiter task joined")
                        .expect_err("the dial failed");
                    let status = tonic::Status::from_error(err);
                    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
                    assert_eq!(
                        io_error_kind_in(&status),
                        Some(io::ErrorKind::ConnectionRefused),
                        "{status:?}"
                    );
                }
                assert_eq!(ch.shared.dials.load(Ordering::Acquire), 1);
                drop(ch);
            }

            let peer = OkPeer::start("127.0.0.1:0").await;
            let brief_hook = EngineDial::default().with_transport_hook(Some(Arc::new(|state| {
                if state == TransportState::Failed {
                    let (_tx, rx) = mpsc::channel::<()>();
                    let _ = rx.recv_timeout(Duration::from_millis(5));
                }
            })));
            for iter in 0..12_u64 {
                let connect_timeout = Duration::from_micros(200 * (iter % 4));
                let ch = Channel::unconnected_with(&peer.url, connect_timeout, &brief_hook)
                    .expect("channel");
                let held = Arc::clone(&ch.shared.dial).lock_owned().await;
                let yields = usize::try_from(iter % 5).expect("small");
                #[expect(clippy::disallowed_methods, reason = "test-only gate release task")]
                let releaser = tokio::spawn(async move {
                    for _ in 0..yields {
                        tokio::task::yield_now().await;
                    }
                    drop(held);
                });
                let mut handles = Vec::new();
                for _ in 0..4 {
                    let mut clone = ch.clone();
                    #[expect(clippy::disallowed_methods, reason = "test-only concurrent caller")]
                    handles.push(tokio::spawn(async move {
                        call(&mut clone, request("/health", tonic::body::Body::empty())).await
                    }));
                }
                for handle in handles {
                    let outcome = handle.await.expect("waiter task joined");
                    if let Err(err) = outcome {
                        let status = tonic::Status::from_error(err);
                        assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
                    }
                }
                let _ = releaser.await;
                drop(ch);
            }
            peer.stop().await;
        });
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("multi-thread eviction and late publication must not deadlock");
    worker.join().expect("helper thread finished cleanly");
}

#[tokio::test(start_paused = true)]
async fn waiter_at_its_deadline_reads_the_failure_a_slow_transport_hook_still_holds() {
    let (in_hook_tx, in_hook_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    // The hook holds only the thread the dial fails on, never this test's own.
    let test_thread = std::thread::current().id();
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        if state == TransportState::Failed {
            let _ = in_hook_tx.send(());
            if std::thread::current().id() != test_thread {
                let _ = release_rx.lock().expect("release_rx").recv();
            }
        }
    })));
    let connect_timeout = Duration::from_millis(300);
    let ch =
        Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial).expect("channel");
    let (tx, rx) = watch::channel(None);
    let dial_deadline = tokio::time::Instant::now() + connect_timeout;
    #[expect(clippy::disallowed_methods, reason = "test-only dial task")]
    let task = tokio::spawn(std::future::pending());
    ch.shared.dials.store(1, Ordering::Release);
    ch.shared
        .slots
        .lock()
        .unwrap()
        .push(Arc::new(super::DialSlot {
            id: 1,
            live_gen: 0,
            dial_deadline,
            evict_at: dial_deadline + super::DIAL_SLOT_GRACE,
            rx,
            task,
            pinned: super::connection::current_thread_runtime_id(),
            runtime: tokio::runtime::Handle::current().id(),
            timed_out: AtomicBool::new(false),
        }));
    let mut waiting = ch.clone();
    let mut waiter = Box::pin(call(
        &mut waiting,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut waiter).is_pending());

    // The dial fails on a thread of its own, which then stays inside the hook.
    let shared = Arc::clone(&ch.shared);
    let finisher = std::thread::spawn(move || {
        let refused = io::Error::new(io::ErrorKind::ConnectionRefused, "refused");
        shared.finish_dial(1, Err(refused.into()), &tx);
    });
    in_hook_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the failed dial reaches the hook");
    assert!(ch.shared.slots.lock().unwrap().is_empty());

    let started = tokio::time::Instant::now();
    let err = tokio::time::timeout(Duration::from_secs(3600), waiter)
        .await
        .expect("the waiter does not wait for the hook to return")
        .expect_err("the dial failed");
    assert_eq!(started.elapsed(), connect_timeout + super::DIAL_SLOT_GRACE);
    let status = tonic::Status::from_error(err);
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::ConnectionRefused),
        "{status:?}"
    );
    assert_eq!(
        ch.shared.dials.load(Ordering::Acquire),
        1,
        "the waiter did not dial again"
    );
    drop(release_tx);
    finisher.join().expect("the dial task's last step");
    drop(waiting);
    drop(ch);
}

#[tokio::test(start_paused = true)]
async fn dial_task_makes_its_connection_live_in_the_step_that_removes_its_slot() {
    let (client, server) = tokio::io::duplex(64 * 1024);
    #[expect(clippy::disallowed_methods, reason = "test-only in-memory peer")]
    let peer = tokio::spawn(serve_grpc_ok(server, |_| {}));
    let ch = Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT).expect("channel");
    let dialled = super::connection::connect_io(
        client,
        "in-memory".to_owned(),
        crate::RequestDeadline::after(DEFAULT_CONNECT_TIMEOUT),
        false,
        None,
    )
    .await
    .expect("in-memory connection");
    let dialled_end = Arc::clone(&dialled.end);
    let (tx, rx) = watch::channel(None);
    let dial_deadline = tokio::time::Instant::now() + DEFAULT_CONNECT_TIMEOUT;
    #[expect(clippy::disallowed_methods, reason = "test-only dial task")]
    let task = tokio::spawn(std::future::pending());
    ch.shared.dials.store(1, Ordering::Release);
    ch.shared
        .slots
        .lock()
        .unwrap()
        .push(Arc::new(super::DialSlot {
            id: 1,
            live_gen: 0,
            dial_deadline,
            evict_at: dial_deadline + super::DIAL_SLOT_GRACE,
            rx,
            task,
            pinned: super::connection::current_thread_runtime_id(),
            runtime: tokio::runtime::Handle::current().id(),
            timed_out: AtomicBool::new(false),
        }));
    let mut waiting = ch.clone();
    let mut waiter = Box::pin(call(
        &mut waiting,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut waiter).is_pending());

    // The commit waits for `live`, which this test holds. A caller reads `slots` before it
    // dials: whenever it can, the slot must still be there.
    let finisher = {
        let live = ch.shared.live.lock().unwrap();
        let shared = Arc::clone(&ch.shared);
        let finisher = std::thread::spawn(move || shared.finish_dial(1, Ok(dialled), &tx));
        let mut held = 0;
        while held < 10_000 && !finisher.is_finished() {
            match ch.shared.slots.try_lock() {
                Ok(slots) => assert_eq!(
                    (slots.len(), held),
                    (1, 0),
                    "the slot left `slots` before its connection was live"
                ),
                Err(std::sync::TryLockError::WouldBlock) => held += 1,
                Err(poisoned) => panic!("{poisoned}"),
            }
            std::thread::yield_now();
        }
        assert_eq!(held, 10_000, "the dial task commits while it holds `slots`");
        assert!(live.is_none());
        finisher
    };
    finisher.join().expect("the dial task's last step");
    assert!(ch.shared.slots.lock().unwrap().is_empty());
    assert!(Arc::ptr_eq(
        &ch.shared
            .live()
            .expect("the dialled connection is live")
            .end,
        &dialled_end,
    ));
    let response = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("the waiter is woken")
        .expect("the waiter uses the dialled connection");
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        ch.shared.dials.load(Ordering::Acquire),
        1,
        "no caller dialled again"
    );
    drop(response);
    drop(waiting);
    drop(ch);
    peer.abort();
}

#[tokio::test(start_paused = true)]
async fn evicted_slot_post_wait_does_not_block_on_unpolled_task_abort() {
    let connect_timeout = Duration::from_millis(200);
    let ch = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held = Arc::clone(&ch.shared.dial).lock_owned().await;
    let mut ch1 = ch.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());

    tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
    assert!(
        futures::poll!(&mut first).is_pending(),
        "first poll past evict_at enters yield_now while slot 1 is still alive"
    );

    let mut ch2 = ch.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());

    let Poll::Ready(Err(err)) = futures::poll!(&mut first) else {
        panic!("evicted slot must return timeout immediately without waiting on unpolled abort");
    };
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::TimedOut),
        "{status:?}"
    );

    drop(first);
    drop(second);
    drop(ch1);
    drop(ch2);
    drop(ch);
    drop(held);
}

#[tokio::test(start_paused = true)]
async fn transport_hook_retain_eviction_reports_failed_once_with_surviving_waiter() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let connect_timeout = Duration::from_millis(300);
    let ch =
        Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial).expect("channel");
    let held = Arc::clone(&ch.shared.dial).lock_owned().await;

    let mut ch1 = ch.clone();
    let mut first = Box::pin(call(
        &mut ch1,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut first).is_pending());

    tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;

    let mut ch2 = ch.clone();
    let mut second = Box::pin(call(
        &mut ch2,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(ch.shared.dials.load(Ordering::Acquire), 2);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "retain eviction of expired slot must emit Failed once immediately"
    );

    let err = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("surviving waiter must complete promptly after retain eviction")
        .expect_err("surviving waiter must observe timeout for evicted slot");
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(io_error_kind_in(&status), Some(io::ErrorKind::TimedOut));
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 300ms")
    );
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "surviving waiter must not emit a duplicate Failed"
    );

    drop(second);
    drop(ch1);
    drop(ch2);
    drop(ch);
    drop(held);
}

#[test]
fn transport_hook_parked_runtime_live_connection_does_not_suppress_failed_redial() {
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

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let ch =
        Channel::unconnected_with(&peer.url, Duration::from_millis(500), &dial).expect("channel");

    let mut ch1 = ch.clone();
    rt1.block_on(async {
        let resp = call(&mut ch1, request("/health", tonic::body::Body::empty()))
            .await
            .expect("rt1 connects and publishes live connection");
        assert_eq!(resp.status(), http::StatusCode::OK);
    });
    assert!(events.lock().expect("events").is_empty());

    rt_peer.block_on(peer.stop());

    let mut ch2 = ch.clone();
    let err = rt2.block_on(async {
        tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut ch2, request("/health", tonic::body::Body::empty())),
        )
        .await
        .expect("rt2 redial fails promptly")
        .expect_err("stopped peer fails rt2 redial")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable);
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "pre-existing parked runtime live connection must not suppress rt2 redial failure"
    );

    drop(ch1);
    drop(ch2);
    drop(ch);
    drop(rt1);
    drop(rt2);
    drop(rt_peer);
}

#[test]
fn transport_hook_failed_other_runtime_redial_allows_fresh_confirmation_on_working_connection() {
    use http_body_util::BodyExt as _;

    let rt_peer = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("rt_peer");
    let (drop_listener_tx, drop_listener_rx) = oneshot::channel::<()>();
    let (listener_dropped_tx, listener_dropped_rx) = oneshot::channel::<()>();
    let (close_conn_tx, close_conn_rx) = oneshot::channel::<()>();
    let (url, peer_task) = rt_peer.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let url = format!("http://{}", listener.local_addr().expect("local addr"));
        #[expect(clippy::disallowed_methods, reason = "test-only open-socket peer")]
        let task = tokio::spawn(async move {
            let (io, _) = listener.accept().await.expect("accept first");
            #[expect(clippy::disallowed_methods, reason = "test-only h2 server")]
            let conn = tokio::spawn(serve_grpc_ok(io, |_| {}));
            let _ = drop_listener_rx.await;
            drop(listener);
            let _ = listener_dropped_tx.send(());
            let _ = close_conn_rx.await;
            conn.abort();
        });
        (url, task)
    });

    let rt1 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt1");
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt2");

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let ch = Channel::unconnected_with(&url, Duration::from_millis(500), &dial).expect("channel");

    let mut ch1 = ch.clone();
    let mut pre_failure_body = rt1.block_on(async {
        let resp = call(&mut ch1, request("/s/m", tonic::body::Body::empty()))
            .await
            .expect("rt1 connects and receives headers");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let follow_up = call(&mut ch1, request("/health", tonic::body::Body::empty()))
            .await
            .expect("second response proves first response frames arrived");
        assert_eq!(follow_up.status(), http::StatusCode::OK);
        let mut body = resp.into_body();
        let data = body
            .frame()
            .await
            .expect("buffered data frame")
            .expect("ok data frame");
        assert!(data.is_data());
        body
    });
    assert!(events.lock().expect("events").is_empty());

    let _ = drop_listener_tx.send(());
    rt_peer.block_on(async {
        let _ = listener_dropped_rx.await;
    });

    let mut ch2 = ch.clone();
    rt2.block_on(async {
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut ch2, request("/Embed", tonic::body::Body::empty())),
        )
        .await
        .expect("rt2 refusal finishes promptly")
        .expect_err("dropped listener refuses rt2 redial");
        assert_eq!(
            tonic::Status::from_error(err).code(),
            tonic::Code::Unavailable
        );
    });
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    rt1.block_on(async {
        let trailers = pre_failure_body
            .frame()
            .await
            .expect("buffered trailers")
            .expect("ok trailers");
        assert!(trailers.is_trailers());
    });
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "reply sent before failed redial must not emit Connected"
    );

    rt1.block_on(async {
        let fresh = call(&mut ch1, request("/Embed", tonic::body::Body::empty()))
            .await
            .expect("fresh RPC succeeds on rt1's still-working connection");
        assert_eq!(fresh.status(), http::StatusCode::OK);
        drain_recv_body(fresh.into_body()).await;
    });
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed, TransportState::Connected],
        "fresh RPC sent after failed redial must confirm the still-working connection"
    );

    rt1.block_on(async {
        let repeat = call(&mut ch1, request("/Embed", tonic::body::Body::empty()))
            .await
            .expect("repeat RPC succeeds");
        drain_recv_body(repeat.into_body()).await;
    });
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed, TransportState::Connected],
        "confirmation must still fire once per failure epoch"
    );

    rt2.block_on(async {
        assert!(
            call(&mut ch2, request("/Embed", tonic::body::Body::empty()))
                .await
                .is_err()
        );
    });
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Failed,
            TransportState::Connected,
            TransportState::Failed,
        ],
    );

    rt1.block_on(async {
        let fresh_after_confirmed = call(&mut ch1, request("/Embed", tonic::body::Body::empty()))
            .await
            .expect("fresh RPC after second failure on previously confirmed connection");
        drain_recv_body(fresh_after_confirmed.into_body()).await;
        let repeat_after = call(&mut ch1, request("/Embed", tonic::body::Body::empty()))
            .await
            .expect("repeat RPC after second confirmation");
        drain_recv_body(repeat_after.into_body()).await;
    });
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Failed,
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Connected,
        ],
        "fresh RPC after a failure on a previously confirmed connection must re-confirm once"
    );

    let _ = close_conn_tx.send(());
    let _ = rt_peer.block_on(peer_task);
    drop(pre_failure_body);
    drop(ch1);
    drop(ch2);
    drop(ch);
    drop(rt1);
    drop(rt2);
    drop(rt_peer);
}

#[test]
fn reentrant_transport_hook_never_deadlocks_channel() {
    use futures::FutureExt as _;

    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("rt");
        rt.block_on(async {
            let make_reentrant = || {
                let slot: Arc<Mutex<Option<Channel>>> = Arc::new(Mutex::new(None));
                let reentered = Arc::new(AtomicUsize::new(0));
                let slot_hook = Arc::clone(&slot);
                let count_hook = Arc::clone(&reentered);
                let dial =
                    EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
                        if state == TransportState::Failed {
                            if let Some(mut clone) = slot_hook.lock().expect("slot").clone() {
                                let mut fut = Box::pin(call(
                                    &mut clone,
                                    request("/health", tonic::body::Body::empty()),
                                ));
                                let _ = fut.as_mut().now_or_never();
                                count_hook.fetch_add(1, Ordering::AcqRel);
                            }
                        }
                    })));
                (slot, reentered, dial)
            };

            let refused = testing::refused_endpoint();
            let (slot1, reentered1, dial1) = make_reentrant();
            let mut ch1 = Channel::unconnected_with(&refused.url, DEFAULT_CONNECT_TIMEOUT, &dial1)
                .expect("ch1");
            *slot1.lock().expect("slot1") = Some(ch1.clone());
            let err1 = call(&mut ch1, request("/health", tonic::body::Body::empty()))
                .await
                .expect_err("refused dial fails");
            assert_eq!(
                tonic::Status::from_error(err1).code(),
                tonic::Code::Unavailable
            );
            assert_eq!(reentered1.load(Ordering::Acquire), 1);
            *slot1.lock().expect("slot1") = None;
            drop(ch1);

            let connect_timeout = Duration::from_millis(200);
            let (slot2, reentered2, dial2) = make_reentrant();
            let ch2 = Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial2)
                .expect("ch2");
            *slot2.lock().expect("slot2") = Some(ch2.clone());
            let held2 = Arc::clone(&ch2.shared.dial).lock_owned().await;
            let mut c2a = ch2.clone();
            let mut first = Box::pin(call(
                &mut c2a,
                request("/health", tonic::body::Body::empty()),
            ));
            assert!(futures::poll!(&mut first).is_pending());
            tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
            let mut c2b = ch2.clone();
            let mut second = Box::pin(call(
                &mut c2b,
                request("/health", tonic::body::Body::empty()),
            ));
            assert!(futures::poll!(&mut second).is_pending());
            assert_eq!(reentered2.load(Ordering::Acquire), 1);
            *slot2.lock().expect("slot2") = None;
            drop(first);
            drop(second);
            drop(c2a);
            drop(c2b);
            drop(ch2);
            drop(held2);

            let (slot3, reentered3, dial3) = make_reentrant();
            let mut ch3 = Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial3)
                .expect("ch3");
            *slot3.lock().expect("slot3") = Some(ch3.clone());
            let held3 = Arc::clone(&ch3.shared.dial).lock_owned().await;
            let err3 = call(&mut ch3, request("/health", tonic::body::Body::empty()))
                .await
                .expect_err("stalled slot evicted at evict_at");
            assert_eq!(
                io_error_kind_in(&tonic::Status::from_error(err3)),
                Some(io::ErrorKind::TimedOut)
            );
            assert_eq!(reentered3.load(Ordering::Acquire), 1);
            *slot3.lock().expect("slot3") = None;
            drop(ch3);
            drop(held3);

            // A dial fails while another slot has expired: the call its hook makes evicts that
            // slot, which raises a second `Failed` from inside the hook of the first.
            let cell4: Arc<Mutex<Option<Channel>>> = Arc::new(Mutex::new(None));
            let depth4 = Arc::new(AtomicUsize::new(0));
            let deepest4 = Arc::new(AtomicUsize::new(0));
            let heard4 = Arc::new(AtomicUsize::new(0));
            let dial4 = EngineDial::default().with_transport_hook(Some(Arc::new({
                let (cell, depth) = (Arc::clone(&cell4), Arc::clone(&depth4));
                let (deepest, heard) = (Arc::clone(&deepest4), Arc::clone(&heard4));
                move |state| {
                    let nested = depth.fetch_add(1, Ordering::AcqRel) + 1;
                    deepest.fetch_max(nested, Ordering::AcqRel);
                    if state == TransportState::Failed {
                        if let Some(mut clone) = cell.lock().expect("cell").clone() {
                            let mut fut = Box::pin(call(
                                &mut clone,
                                request("/health", tonic::body::Body::empty()),
                            ));
                            let _ = fut.as_mut().now_or_never();
                        }
                        heard.fetch_add(1, Ordering::AcqRel);
                    }
                    depth.fetch_sub(1, Ordering::AcqRel);
                }
            })));
            let ch4 = Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial4)
                .expect("ch4");
            *cell4.lock().expect("cell4") = Some(ch4.clone());
            let held4 = Arc::clone(&ch4.shared.dial).lock_owned().await;
            let mut c4 = ch4.clone();
            let mut parked = Box::pin(call(
                &mut c4,
                request("/health", tonic::body::Body::empty()),
            ));
            assert!(futures::poll!(&mut parked).is_pending());
            let (tx_b, rx_b) = watch::channel(None);
            let later = tokio::time::Instant::now() + Duration::from_secs(60);
            #[expect(clippy::disallowed_methods, reason = "test-only dial task")]
            let task_b = tokio::spawn(std::future::pending());
            ch4.shared.dials.store(2, Ordering::Release);
            ch4.shared
                .slots
                .lock()
                .unwrap()
                .push(Arc::new(super::DialSlot {
                    id: 2,
                    live_gen: 0,
                    dial_deadline: later,
                    evict_at: later,
                    rx: rx_b,
                    task: task_b,
                    pinned: super::connection::current_thread_runtime_id(),
                    runtime: tokio::runtime::Handle::current().id(),
                    timed_out: AtomicBool::new(false),
                }));
            tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
            assert_eq!(ch4.shared.slots.lock().unwrap().len(), 2);
            let refused = io::Error::new(io::ErrorKind::ConnectionRefused, "refused");
            ch4.shared.finish_dial(2, Err(refused.into()), &tx_b);
            assert_eq!(
                heard4.load(Ordering::Acquire),
                2,
                "the failed dial and the evicted slot each report Failed"
            );
            assert_eq!(
                deepest4.load(Ordering::Acquire),
                1,
                "the second Failed waits for the hook of the first to return"
            );
            assert_eq!(ch4.shared.dials.load(Ordering::Acquire), 3);
            *cell4.lock().expect("cell4") = None;
            drop(parked);
            drop(c4);
            drop(ch4);
            drop(held4);
        });
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("reentrant transport hook must not deadlock channel");
    worker.join().expect("helper thread finished cleanly");
}

#[cfg(feature = "test-util")]
#[test]
fn migrated_waiter_returning_to_original_runtime_propagates_published_failure() {
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt_b");

    let (fail_a_tx, fail_a_rx) = oneshot::channel::<()>();
    let fail_a_rx = Arc::new(Mutex::new(Some(fail_a_rx)));
    let calls = Arc::new(AtomicUsize::new(0));
    let channel = Channel::from_connector({
        let fail_a_rx = Arc::clone(&fail_a_rx);
        let calls = Arc::clone(&calls);
        move || {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            let fail_a_rx = Arc::clone(&fail_a_rx);
            async move {
                if n == 0 {
                    let rx = fail_a_rx.lock().unwrap().take().expect("first dial gate");
                    let _ = rx.await;
                    let (client_io, server_io) = tokio::io::duplex(64);
                    drop(server_io);
                    Ok(client_io)
                } else {
                    std::future::pending::<io::Result<DuplexStream>>().await
                }
            }
        }
    });
    let mut ch = channel.clone();
    let mut rpc = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    let slot_a = Arc::clone(
        channel
            .shared
            .slots
            .lock()
            .unwrap()
            .first()
            .expect("slot_a"),
    );
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    rt_b.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 2);

    let _ = fail_a_tx.send(());
    rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !slot_a.task.is_finished() || slot_a.rx.borrow().is_none() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rt_a dial finishes with preface failure");
    });
    assert!(
        slot_a.rx.borrow().as_ref().is_some_and(Result::is_err),
        "slot_a must have published its preface error"
    );
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 1);

    let mut ch_a2 = channel.clone();
    let mut other_a = Box::pin(call(
        &mut ch_a2,
        request("/health", tonic::body::Body::empty()),
    ));
    rt_a.block_on(async {
        assert!(futures::poll!(&mut other_a).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 2);

    let err = rt_a.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), rpc)
            .await
            .expect("returning waiter completes immediately instead of joining unrelated A dial")
            .expect_err("returning waiter propagates rt_a transport failure")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(has_connect_error_in(&status), "{status:?}");
    assert!(is_transport_failure(&status), "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::BrokenPipe),
        "{status:?}"
    );
    assert_eq!(dial_failure_without_peer(&status), None, "{status:?}");
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);

    drop(other_a);
    drop(ch_a2);
    drop(slot_a);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
}

#[tokio::test(start_paused = true)]
async fn premature_dial_aborts_classify_consistently_across_early_and_late_waiters() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let connect_timeout = Duration::from_millis(300);
    let channel = Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial)
        .expect("unconnected channel");
    let held = Arc::clone(&channel.shared.dial).lock_owned().await;

    let mut ch_early = channel.clone();
    let mut ch_late = channel.clone();
    let mut early = Box::pin(call(
        &mut ch_early,
        request("/health", tonic::body::Body::empty()),
    ));
    let mut late = Box::pin(call(
        &mut ch_late,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut early).is_pending());
    assert!(futures::poll!(&mut late).is_pending());

    let slot1 = Arc::clone(channel.shared.slots.lock().unwrap().first().expect("slot1"));
    slot1.task.abort();
    while !slot1.task.is_finished() {
        tokio::task::yield_now().await;
    }

    assert!(futures::poll!(&mut early).is_pending());
    assert!(futures::poll!(&mut late).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    let slot2 = Arc::clone(channel.shared.slots.lock().unwrap().first().expect("slot2"));
    assert_ne!(slot1.id, slot2.id);
    slot2.task.abort();
    while !slot2.task.is_finished() {
        tokio::task::yield_now().await;
    }

    let early_err = early
        .await
        .expect_err("early waiter fails with local abort");
    tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE + Duration::from_millis(50))
        .await;
    let late_err = late
        .await
        .expect_err("late waiter after evict_at still fails with local abort");

    for (label, err) in [("early", early_err), ("late", late_err)] {
        let status = tonic::Status::from_error(err);
        assert_eq!(
            status.code(),
            tonic::Code::Unavailable,
            "{label}: {status:?}"
        );
        assert_eq!(
            io_error_kind_in(&status),
            Some(io::ErrorKind::Interrupted),
            "{label}: {status:?}"
        );
        assert!(!has_connect_error_in(&status), "{label}: {status:?}");
        assert_eq!(
            dial_failure_without_peer(&status),
            Some("dial ended without an outcome"),
            "{label}: {status:?}"
        );
        assert!(!is_transport_failure(&status), "{label}: {status:?}");
    }
    assert!(
        events.lock().expect("events").is_empty(),
        "premature aborts must not emit TransportState::Failed"
    );

    let ch_only_late = Channel::unconnected_with("http://127.0.0.1:1", connect_timeout, &dial)
        .expect("second channel");
    let held2 = Arc::clone(&ch_only_late.shared.dial).lock_owned().await;
    let mut ch3 = ch_only_late.clone();
    let mut solo = Box::pin(call(
        &mut ch3,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut solo).is_pending());
    let s1 = Arc::clone(
        ch_only_late
            .shared
            .slots
            .lock()
            .unwrap()
            .first()
            .expect("s1"),
    );
    s1.task.abort();
    while !s1.task.is_finished() {
        tokio::task::yield_now().await;
    }
    assert!(futures::poll!(&mut solo).is_pending());
    let s2 = Arc::clone(
        ch_only_late
            .shared
            .slots
            .lock()
            .unwrap()
            .first()
            .expect("s2"),
    );
    s2.task.abort();
    while !s2.task.is_finished() {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE + Duration::from_millis(50))
        .await;
    let solo_status = tonic::Status::from_error(solo.await.expect_err("solo late abort"));
    assert_eq!(
        io_error_kind_in(&solo_status),
        Some(io::ErrorKind::Interrupted),
        "{solo_status:?}"
    );
    assert!(!has_connect_error_in(&solo_status), "{solo_status:?}");
    assert!(events.lock().expect("events").is_empty());

    drop(ch3);
    drop(ch_only_late);
    drop(ch_early);
    drop(ch_late);
    drop(channel);
    drop(held2);
    drop(held);
}

#[cfg(feature = "test-util")]
#[tokio::test]
async fn ready_bounds_redial_after_consecutive_immediately_dead_connections() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (drop1_tx, drop1_rx) = oneshot::channel::<()>();
    let (drop2_tx, drop2_rx) = oneshot::channel::<()>();
    let drops = Arc::new(Mutex::new([Some(drop1_rx), Some(drop2_rx)]));
    let channel = Channel::from_connector({
        let calls = Arc::clone(&calls);
        let drops = Arc::clone(&drops);
        move || {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            let rx = drops.lock().unwrap().get_mut(n).and_then(Option::take);
            async move {
                let Some(rx) = rx else {
                    return Err(io::Error::other("unexpected third dial"));
                };
                let (client_io, server_io) = tokio::io::duplex(64 * 1024);
                #[expect(clippy::disallowed_methods, reason = "test-only short-lived peer")]
                tokio::spawn(async move {
                    let mut serve = Box::pin(serve_grpc_ok(server_io, |_| {}));
                    tokio::select! {
                        () = &mut serve => {}
                        _ = rx => {}
                    }
                });
                Ok(client_io)
            }
        }
    });

    let held1 = channel.shared.dial.lock().await;
    let mut ch = channel.clone();
    let mut rpc = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));
    assert!(futures::poll!(&mut rpc).is_pending());
    drop(held1);

    let mut conn1 = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(c) = channel.shared.live() {
                break c;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first connection published");
    let _ = drop1_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), async {
        while poll_fn(|cx| conn1.requests.poll_ready(cx)).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("first connection observed EOF");

    let held2 = channel.shared.dial.lock().await;
    assert!(futures::poll!(&mut rpc).is_pending());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    drop(held2);

    let mut conn2 = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(c) = channel.shared.live() {
                if !Arc::ptr_eq(&c.end, &conn1.end) {
                    break c;
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("second connection published");
    let _ = drop2_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), async {
        while poll_fn(|cx| conn2.requests.poll_ready(cx)).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("second connection observed EOF");

    let err = tokio::time::timeout(Duration::from_secs(2), rpc)
        .await
        .expect("ready fails cleanly after one redial")
        .expect_err("second dead connection must return its transport failure");
    let status = tonic::Status::from_error(err);
    assert!(is_transport_failure(&status), "{status:?}");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    drop(conn1);
    drop(conn2);
    drop(ch);
    drop(channel);
}

#[test]
fn transport_hook_parked_connection_buffered_reply_cannot_undo_failed_redial() {
    use http_body_util::BodyExt as _;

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

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let ch =
        Channel::unconnected_with(&peer.url, Duration::from_millis(500), &dial).expect("channel");

    let mut ch1 = ch.clone();
    let mut body = rt1.block_on(async {
        let resp = call(&mut ch1, request("/s/m", tonic::body::Body::empty()))
            .await
            .expect("rt1 connects and receives response headers");
        assert_eq!(resp.status(), http::StatusCode::OK);
        let follow_up = call(&mut ch1, request("/health", tonic::body::Body::empty()))
            .await
            .expect("second response proves first response data and trailers arrived");
        assert_eq!(follow_up.status(), http::StatusCode::OK);
        let mut body = resp.into_body();
        let data = body
            .frame()
            .await
            .expect("buffered data frame")
            .expect("ok data frame");
        assert!(data.is_data());
        body
    });
    assert!(
        events.lock().expect("events").is_empty(),
        "unconfirmed response must not emit Connected before trailers are drained"
    );

    rt_peer.block_on(peer.stop());

    let mut ch2 = ch.clone();
    let err = rt2.block_on(async {
        tokio::time::timeout(
            Duration::from_secs(2),
            call(&mut ch2, request("/s/m", tonic::body::Body::empty())),
        )
        .await
        .expect("rt2 redial fails promptly")
        .expect_err("stopped peer fails rt2 redial")
    });
    assert_eq!(
        tonic::Status::from_error(err).code(),
        tonic::Code::Unavailable
    );
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    rt2.block_on(async {
        let trailers = body
            .frame()
            .await
            .expect("buffered trailers arrive without driving rt1")
            .expect("ok trailers");
        assert!(trailers.is_trailers());
    });
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "draining buffered reply from parked connection must not emit Connected and undo Failed"
    );

    drop(body);
    drop(ch1);
    drop(ch2);
    drop(ch);
    drop(rt1);
    drop(rt2);
    drop(rt_peer);
}

#[test]
fn migrated_waiter_returning_to_original_runtime_replays_recorded_timeout() {
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_b");

    let connect_timeout = Duration::from_millis(200);
    let channel = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    let mut ch = channel.clone();
    let mut rpc = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    let slot_a = Arc::clone(
        channel
            .shared
            .slots
            .lock()
            .unwrap()
            .first()
            .expect("slot_a"),
    );
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    rt_b.block_on(async {
        tokio::time::advance(Duration::from_millis(100)).await;
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 2);

    let err = rt_a.block_on(async {
        tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
        tokio::time::timeout(Duration::from_secs(2), rpc)
            .await
            .expect("returning waiter completes immediately on evicted rt_a timeout")
            .expect_err("returning waiter must replay rt_a timeout")
    });
    assert!(slot_a.timed_out.load(Ordering::Acquire));
    assert!(slot_a.rx.borrow().is_none());
    assert_eq!(channel.shared.slots.lock().unwrap().len(), 1);
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(has_connect_error_in(&status), "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::TimedOut),
        "{status:?}"
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 200ms"),
        "{status:?}"
    );
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    drop(held);
    drop(slot_a);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
}

#[test]
fn migrated_waiter_during_timeout_yield_consumes_published_failure() {
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_c");

    let connect_timeout = Duration::from_millis(200);
    let channel = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    let mut ch = channel.clone();
    let mut rpc = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    rt_b.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let slot_b = Arc::clone(
        channel
            .shared
            .slots
            .lock()
            .unwrap()
            .iter()
            .find(|s| s.id == 2)
            .expect("slot_b"),
    );

    rt_b.block_on(async {
        tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
        assert!(
            futures::poll!(&mut rpc).is_pending(),
            "poll past evict_at must enter yield_now while slot_b is still alive"
        );
    });
    assert!(slot_b.rx.borrow().is_none());

    drop(held);
    rt_b.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !slot_b.task.is_finished() || slot_b.rx.borrow().is_none() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("slot_b publishes its timeout before waiter resumes on rt_c");
    });
    assert!(slot_b.rx.borrow().as_ref().is_some_and(Result::is_err));

    let err = rt_c.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), rpc)
            .await
            .expect("resumed waiter on rt_c completes immediately")
            .expect_err("resumed waiter must return published timeout from slot_b")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(has_connect_error_in(&status), "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::TimedOut),
        "{status:?}"
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 200ms"),
        "{status:?}"
    );
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);

    drop(slot_b);
    drop(ch);
    drop(channel);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
}

#[test]
fn migrated_waiter_preserves_timeout_recorded_by_peer_waiter_before_exhaustion() {
    let rt_a = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_a");
    let rt_b = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_b");
    let rt_c = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("rt_c");

    let connect_timeout = Duration::from_millis(200);
    let channel = Channel::unconnected("http://127.0.0.1:1", connect_timeout).expect("channel");
    let held = rt_a.block_on(Arc::clone(&channel.shared.dial).lock_owned());
    let mut ch = channel.clone();
    let mut rpc = Box::pin(call(
        &mut ch,
        request("/health", tonic::body::Body::empty()),
    ));

    rt_a.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 1);

    rt_b.block_on(async {
        assert!(futures::poll!(&mut rpc).is_pending());
    });
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 2);
    let slot_b = Arc::clone(
        channel
            .shared
            .slots
            .lock()
            .unwrap()
            .iter()
            .find(|s| s.id == 2)
            .expect("slot_b"),
    );

    let mut ch_b2 = channel.clone();
    let mut peer_b = Box::pin(call(
        &mut ch_b2,
        request("/health", tonic::body::Body::empty()),
    ));
    rt_b.block_on(async {
        tokio::time::advance(connect_timeout + super::DIAL_SLOT_GRACE).await;
        assert!(
            futures::poll!(&mut rpc).is_pending(),
            "original waiter enters yield_now while slot_b is still alive"
        );
        assert!(
            futures::poll!(&mut peer_b).is_pending(),
            "second B waiter evicts stalled slot_b and records timed_out"
        );
    });
    assert!(slot_b.timed_out.load(Ordering::Acquire));
    assert!(slot_b.rx.borrow().is_none());
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);

    let err = rt_c.block_on(async {
        tokio::time::timeout(Duration::from_secs(2), rpc)
            .await
            .expect("resumed waiter on rt_c completes immediately")
            .expect_err("resumed waiter must preserve slot_b timeout instead of Interrupted")
    });
    let status = tonic::Status::from_error(err);
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    assert!(has_connect_error_in(&status), "{status:?}");
    assert_eq!(
        io_error_kind_in(&status),
        Some(io::ErrorKind::TimedOut),
        "{status:?}"
    );
    assert_eq!(
        dial_failure_without_peer(&status),
        Some("no connection within 200ms"),
        "{status:?}"
    );
    assert_eq!(channel.shared.dials.load(Ordering::Acquire), 3);

    drop(peer_b);
    drop(ch_b2);
    drop(slot_b);
    drop(ch);
    drop(channel);
    drop(held);
    drop(rt_a);
    drop(rt_b);
    drop(rt_c);
}

#[cfg(feature = "engine-port")]
#[tokio::test]
async fn premature_dial_abort_produces_skipped_basic_worker_health_probe() {
    use smg_worker::{
        connection::engine::{EngineConnection, EngineConnector, NoConnector, ZmqLink},
        identity::{basic::Worker, builder::BasicWorkerBuilder, error::WorkerError},
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    struct SharedChannelConnector(Channel);

    impl std::fmt::Debug for SharedChannelConnector {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SharedChannelConnector")
        }
    }

    #[async_trait::async_trait]
    impl EngineConnector for SharedChannelConnector {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            let client = crate::SglangSchedulerClient::from_channel(
                self.0.clone(),
                Arc::new(NoopTraceInjector),
            );
            Ok(Arc::new(client))
        }
        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("grpc only".into())
        }
        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let channel = Channel::unconnected("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT)
        .expect("unconnected channel");
    let held = Arc::clone(&channel.shared.dial).lock_owned().await;
    let worker = Arc::new(
        BasicWorkerBuilder::<NoConnector>::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                failure_threshold: 1,
                timeout_secs: 5,
                ..Default::default()
            })
            .engine_connector(Arc::new(SharedChannelConnector(channel.clone())))
            .build(),
    );

    let mut probe = Box::pin(worker.check_health_async());
    assert!(futures::poll!(&mut probe).is_pending());

    let slot1 = Arc::clone(channel.shared.slots.lock().unwrap().first().expect("slot1"));
    slot1.task.abort();
    while !slot1.task.is_finished() {
        tokio::task::yield_now().await;
    }

    assert!(futures::poll!(&mut probe).is_pending());
    let slot2 = Arc::clone(channel.shared.slots.lock().unwrap().first().expect("slot2"));
    slot2.task.abort();
    while !slot2.task.is_finished() {
        tokio::task::yield_now().await;
    }

    let err = tokio::time::timeout(Duration::from_secs(2), probe)
        .await
        .expect("aborted health probe completes immediately")
        .expect_err("skipped health probe returns marker error");
    match err {
        WorkerError::HealthCheckFailed { reason, .. } => {
            assert_eq!(reason, "health probe skipped: local dial abort");
        }
        other => panic!("expected skipped HealthCheckFailed, got {other:?}"),
    }

    drop(slot1);
    drop(slot2);
    drop(held);
}
