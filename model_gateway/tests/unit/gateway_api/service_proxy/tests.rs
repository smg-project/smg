use std::{
    convert::Infallible,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener},
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{
        header::{
            HeaderName, HeaderValue, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, HOST, LOCATION, TE,
            TRAILER, TRANSFER_ENCODING,
        },
        HeaderMap, Method, Request, Response, StatusCode, Uri, Version,
    },
    routing::{any, get, post},
    Router,
};
use axum_server::tls_rustls::RustlsConfig;
use bytes::Bytes;
use futures_util::StreamExt;
use http_body::{Body as HttpBody, Frame};
use http_body_util::BodyExt;
use hyper::{
    body::Incoming,
    server::conn::{http1, http2},
    service::service_fn,
};
use hyper_util::rt::{TokioExecutor, TokioIo};
use openssl::{
    asn1::Asn1Time,
    bn::BigNum,
    hash::MessageDigest,
    pkey::PKey,
    rsa::Rsa,
    x509::{extension::SubjectAlternativeName, X509NameBuilder, X509},
};
use rustls::{
    pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName},
    ClientConfig, RootCertStore, ServerConfig,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, Barrier, Mutex, Notify},
};
use tokio_stream::wrappers::ReceiverStream;
use url::Url;

use super::*;
use crate::routers::error::{extract_error_code_from_response, HEADER_X_SMG_ERROR_CODE};

async fn spawn_mock_server(app: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock upstream server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

/// Minimal `http_body::Body` yielding one data chunk followed by one trailer frame.
struct DataAndTrailersBody {
    data: Option<Bytes>,
    trailers: Option<HeaderMap>,
}

impl DataAndTrailersBody {
    fn new(data: Bytes, trailers: HeaderMap) -> Self {
        Self {
            data: Some(data),
            trailers: Some(trailers),
        }
    }
}

impl HttpBody for DataAndTrailersBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if let Some(chunk) = self.data.take() {
            return Poll::Ready(Some(Ok(Frame::data(chunk))));
        }
        if let Some(trailers) = self.trailers.take() {
            return Poll::Ready(Some(Ok(Frame::trailers(trailers))));
        }
        Poll::Ready(None)
    }
}

fn generate_self_signed_cert(dns_san: &str) -> (CertificateDer<'static>, PrivateKeyDer<'static>) {
    let rsa = Rsa::generate(2048).unwrap();
    let pkey = PKey::from_rsa(rsa).unwrap();

    let mut name_builder = X509NameBuilder::new().unwrap();
    name_builder.append_entry_by_text("CN", dns_san).unwrap();
    let name = name_builder.build();

    let mut cert_builder = X509::builder().unwrap();
    cert_builder.set_version(2).unwrap();
    let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
    cert_builder.set_serial_number(&serial).unwrap();
    cert_builder.set_subject_name(&name).unwrap();
    cert_builder.set_issuer_name(&name).unwrap();
    cert_builder.set_pubkey(&pkey).unwrap();
    cert_builder
        .set_not_before(&Asn1Time::days_from_now(0).unwrap())
        .unwrap();
    cert_builder
        .set_not_after(&Asn1Time::days_from_now(7).unwrap())
        .unwrap();

    let san = SubjectAlternativeName::new()
        .dns(dns_san)
        .build(&cert_builder.x509v3_context(None, None))
        .unwrap();
    cert_builder.append_extension(san).unwrap();
    cert_builder.sign(&pkey, MessageDigest::sha256()).unwrap();

    let cert_der = CertificateDer::from(cert_builder.build().to_der().unwrap());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        pkey.private_key_to_pkcs8().unwrap(),
    ));
    (cert_der, key_der)
}

#[tokio::test]
async fn streams_binary_json_and_redirect_verbatim() {
    let app = Router::new()
        .route(
            "/echo",
            post(|headers: HeaderMap, body: Bytes| async move {
                let ct = headers
                    .get(CONTENT_TYPE)
                    .cloned()
                    .unwrap_or_else(|| HeaderValue::from_static("application/octet-stream"));
                let mut resp = Response::new(Body::from(body));
                *resp.status_mut() = StatusCode::CREATED;
                resp.headers_mut().insert(CONTENT_TYPE, ct);
                resp
            }),
        )
        .route(
            "/redirect",
            get(|| async {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = StatusCode::FOUND;
                resp.headers_mut().insert(
                    LOCATION,
                    HeaderValue::from_static("https://other.example/new"),
                );
                resp
            }),
        );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    // Arbitrary non-UTF-8 binary payload.
    let raw_bytes = Bytes::from_static(&[0x00, 0xFF, 0x80, 0xDE, 0xAD, 0xBE, 0xEF]);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/echo")
        .header(CONTENT_TYPE, "application/octet-stream")
        .body(Body::from(raw_bytes.clone()))
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/octet-stream"
    );
    let got = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(got, raw_bytes);

    // Non-OpenAI JSON passes through verbatim without schema validation.
    let json_bytes = Bytes::from_static(br#"{"arbitrary":true,"nested":[1,2,3]}"#);
    let req = Request::builder()
        .method(Method::POST)
        .uri("/echo")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(json_bytes.clone()))
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        json_bytes
    );

    // Redirect responses are forwarded verbatim, never followed by the proxy.
    let req = Request::builder()
        .method(Method::GET)
        .uri("/redirect")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::FOUND);
    assert_eq!(
        resp.headers().get(LOCATION).unwrap(),
        "https://other.example/new"
    );
}

#[tokio::test]
async fn streams_sse_chunks_without_buffering() {
    let (chunk_tx, chunk_rx) = mpsc::channel::<Bytes>(4);
    let rx_slot = Arc::new(Mutex::new(Some(chunk_rx)));
    let app = Router::new().route(
        "/events",
        get(move || {
            let rx_slot = rx_slot.clone();
            async move {
                let rx = rx_slot.lock().await.take().unwrap();
                let stream = ReceiverStream::new(rx).map(Ok::<Bytes, Infallible>);
                let mut resp = Response::new(Body::from_stream(stream));
                resp.headers_mut()
                    .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
                resp
            }
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    chunk_tx
        .send(Bytes::from_static(b"data: first\n\n"))
        .await
        .unwrap();

    let req = Request::builder()
        .method(Method::GET)
        .uri("/events")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );

    let mut stream = resp.into_body().into_data_stream();
    // First event must arrive BEFORE the upstream sends the second or closes.
    let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("timed out waiting for first SSE chunk")
        .unwrap()
        .unwrap();
    assert_eq!(first, Bytes::from_static(b"data: first\n\n"));

    chunk_tx
        .send(Bytes::from_static(b"data: second\n\n"))
        .await
        .unwrap();
    drop(chunk_tx);

    let second = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("timed out waiting for second SSE chunk")
        .unwrap()
        .unwrap();
    assert_eq!(second, Bytes::from_static(b"data: second\n\n"));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn strips_hop_by_hop_headers_and_applies_forwarded_and_mutations() {
    let (seen_tx, mut seen_rx) = mpsc::channel::<HeaderMap>(1);
    let app = Router::new().route(
        "/inspect",
        any(move |headers: HeaderMap| {
            let seen_tx = seen_tx.clone();
            async move {
                let _ = seen_tx.send(headers).await;
                let mut resp = Response::new(Body::from("ok"));
                let h = resp.headers_mut();
                h.insert(CONNECTION, HeaderValue::from_static("X-Resp-Hop"));
                h.insert(
                    HeaderName::from_static("x-resp-hop"),
                    HeaderValue::from_static("drop-me"),
                );
                h.insert(KEEP_ALIVE, HeaderValue::from_static("timeout=5"));
                h.insert(
                    HeaderName::from_static("x-resp-replace"),
                    HeaderValue::from_static("old"),
                );
                h.insert(
                    HeaderName::from_static("x-resp-append"),
                    HeaderValue::from_static("one"),
                );
                h.insert(
                    HeaderName::from_static("x-resp-remove"),
                    HeaderValue::from_static("gone"),
                );
                resp
            }
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();

    let mut target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());
    target.request_headers = HeaderMutations {
        set: vec![(
            HeaderName::from_static("x-req-set"),
            HeaderValue::from_static("new"),
        )],
        add: vec![(
            HeaderName::from_static("x-req-add"),
            HeaderValue::from_static("two"),
        )],
        remove: vec![HeaderName::from_static("x-req-remove")],
    };
    target.response_headers = HeaderMutations {
        set: vec![(
            HeaderName::from_static("x-resp-replace"),
            HeaderValue::from_static("new"),
        )],
        add: vec![(
            HeaderName::from_static("x-resp-append"),
            HeaderValue::from_static("two"),
        )],
        remove: vec![HeaderName::from_static("x-resp-remove")],
    };

    let mut req = Request::builder()
        .method(Method::GET)
        .uri("/inspect?k=v")
        .header(HOST, "public.example.com")
        .header(CONNECTION, "X-Custom-Hop, X-Second-Hop, TE")
        .header("x-custom-hop", "strip")
        .header("x-second-hop", "strip")
        .header("keep-alive", "timeout=10")
        .header("proxy-authenticate", "Basic")
        .header("proxy-authorization", "Basic abc")
        .header("proxy-connection", "keep-alive")
        .header("te", "gzip, trailers")
        .header("trailers", "legacy-hop-by-hop")
        .header("upgrade", "h2c")
        .header("x-forwarded-for", "198.51.100.7")
        .header("x-req-set", "old")
        .header("x-req-add", "one")
        .header("x-req-remove", "drop")
        .body(Body::empty())
        .unwrap();
    req.extensions_mut().insert(ConnectInfo(SocketAddr::new(
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 9)),
        44321,
    )));

    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);

    let upstream_headers = seen_rx.recv().await.unwrap();
    for forbidden in [
        "x-custom-hop",
        "x-second-hop",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "trailers",
        "upgrade",
        "x-req-remove",
    ] {
        assert!(
            !upstream_headers.contains_key(forbidden),
            "header {forbidden} should have been stripped"
        );
    }
    // RFC 9110 §7.6.1: `TE: trailers` survives while non-trailers codings (`gzip`) are stripped.
    assert_eq!(upstream_headers.get(TE).unwrap(), "trailers");
    assert_eq!(
        upstream_headers.get("x-forwarded-for").unwrap(),
        "198.51.100.7, 10.0.0.9"
    );
    assert_eq!(upstream_headers.get("x-forwarded-proto").unwrap(), "http");
    assert_eq!(
        upstream_headers.get("x-forwarded-host").unwrap(),
        "public.example.com"
    );
    assert_eq!(upstream_headers.get("x-req-set").unwrap(), "new");
    let added: Vec<&str> = upstream_headers
        .get_all("x-req-add")
        .iter()
        .map(|v| v.to_str().unwrap())
        .collect();
    assert_eq!(added, vec!["one", "two"]);

    // Verify `TE` without `trailers` is stripped completely.
    let mut te_only_gzip = HeaderMap::new();
    te_only_gzip.insert(TE, HeaderValue::from_static("gzip, deflate"));
    let filtered = strip_request_hop_by_hop_headers(&te_only_gzip);
    assert!(!filtered.contains_key(TE));

    // Verify response hop-by-hop stripping and response header mutations.
    assert!(!resp.headers().contains_key("x-resp-hop"));
    assert!(!resp.headers().contains_key("keep-alive"));
    assert!(!resp.headers().contains_key("connection"));
    assert!(!resp.headers().contains_key("x-resp-remove"));
    assert_eq!(resp.headers().get("x-resp-replace").unwrap(), "new");
    let resp_added: Vec<&str> = resp
        .headers()
        .get_all("x-resp-append")
        .iter()
        .map(|v| v.to_str().unwrap())
        .collect();
    assert_eq!(resp_added, vec!["one", "two"]);
}

#[tokio::test]
async fn preserves_raw_encoded_dot_segments_verbatim() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (line_tx, line_rx) = oneshot::channel::<String>();
    #[expect(
        clippy::disallowed_methods,
        reason = "raw TCP stub server lives for the duration of the unit test"
    )]
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = vec![0u8; 2048];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let raw = String::from_utf8_lossy(&buf[..n]);
            let request_line = raw.lines().next().unwrap_or("").to_owned();
            let _ = line_tx.send(request_line);
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await;
        }
    });

    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    let req = Request::builder()
        .method(Method::GET)
        .uri("/public/%2e%2e/admin?a=1&b=%20")
        .header(HOST, "api.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);

    let request_line = line_rx.await.unwrap();
    assert_eq!(
        request_line, "GET /public/%2e%2e/admin?a=1&b=%20 HTTP/1.1",
        "proxy must forward raw encoded dot segments verbatim without WHATWG normalization"
    );

    // Also verify direct URI builder preserves literal and percent-encoded dot segments.
    let encoded: Uri = "/public/%2e%2e/admin?a=1".parse().unwrap();
    assert_eq!(
        build_upstream_uri(&Url::parse("http://10.0.0.5:8080").unwrap(), &encoded)
            .unwrap()
            .to_string(),
        "http://10.0.0.5:8080/public/%2e%2e/admin?a=1"
    );
    let literal: Uri = "/public/../admin?x=1".parse().unwrap();
    assert_eq!(
        build_upstream_uri(&Url::parse("http://10.0.0.5:8080").unwrap(), &literal)
            .unwrap()
            .to_string(),
        "http://10.0.0.5:8080/public/../admin?x=1"
    );
}

#[tokio::test]
async fn round_trips_bidirectional_http2_trailers_and_te_trailers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = oneshot::channel::<(Option<String>, Bytes, Option<HeaderMap>)>();
    let seen_slot = Arc::new(Mutex::new(Some(seen_tx)));

    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTP/2 server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await {
            let io = TokioIo::new(stream);
            let seen_slot = seen_slot.clone();
            let service = service_fn(move |req: Request<Incoming>| {
                let seen_slot = seen_slot.clone();
                async move {
                    let te = req
                        .headers()
                        .get(TE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    let collected = req.into_body().collect().await.unwrap();
                    let req_trailers = collected.trailers().cloned();
                    let req_bytes = collected.to_bytes();
                    if let Some(tx) = seen_slot.lock().await.take() {
                        let _ = tx.send((te, req_bytes, req_trailers));
                    }

                    let mut resp_trailers = HeaderMap::new();
                    resp_trailers.insert(
                        HeaderName::from_static("grpc-status"),
                        HeaderValue::from_static("0"),
                    );
                    resp_trailers.insert(
                        HeaderName::from_static("grpc-message"),
                        HeaderValue::from_static("ok"),
                    );
                    let resp_body = Body::new(DataAndTrailersBody::new(
                        Bytes::from_static(b"grpc-payload"),
                        resp_trailers,
                    ));
                    let mut resp = Response::new(resp_body);
                    resp.headers_mut()
                        .insert(CONTENT_TYPE, HeaderValue::from_static("application/grpc"));
                    Ok::<_, Infallible>(resp)
                }
            });
            let _ = http2::Builder::new(TokioExecutor::new())
                .serve_connection(io, service)
                .await;
        }
    });

    let config = ServiceProxyConfig::default();
    let h2_client = ServiceProxyClient::http2_prior_knowledge(&config).unwrap();
    let proxy = ServiceProxy::with_client(h2_client, config);
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    let mut req_trailers = HeaderMap::new();
    req_trailers.insert(
        HeaderName::from_static("x-req-trailer"),
        HeaderValue::from_static("client-sig"),
    );
    let req = Request::builder()
        .method(Method::POST)
        .uri("/pkg.Svc/Call")
        .header(CONTENT_TYPE, "application/grpc")
        .header(TE, "gzip, trailers")
        .body(Body::new(DataAndTrailersBody::new(
            Bytes::from_static(b"req-payload"),
            req_trailers,
        )))
        .unwrap();

    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "application/grpc"
    );

    let collected = resp.into_body().collect().await.unwrap();
    let resp_trailers = collected
        .trailers()
        .cloned()
        .expect("expected HTTP/2 response trailers to survive proxy");
    assert_eq!(collected.to_bytes(), Bytes::from_static(b"grpc-payload"));
    assert_eq!(resp_trailers.get("grpc-status").unwrap(), "0");
    assert_eq!(resp_trailers.get("grpc-message").unwrap(), "ok");

    let (seen_te, seen_body, seen_req_trailers) = seen_rx.await.unwrap();
    assert_eq!(seen_te.as_deref(), Some("trailers"));
    assert_eq!(seen_body, Bytes::from_static(b"req-payload"));
    let seen_req_trailers =
        seen_req_trailers.expect("expected HTTP/2 request trailers to reach upstream");
    assert_eq!(
        seen_req_trailers.get("x-req-trailer").unwrap(),
        "client-sig"
    );
}

#[tokio::test]
async fn round_trips_bidirectional_http1_chunked_trailers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = oneshot::channel::<(Bytes, Option<HeaderMap>)>();
    let seen_slot = Arc::new(Mutex::new(Some(seen_tx)));

    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTP/1.1 server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        if let Ok((stream, _)) = listener.accept().await {
            let io = TokioIo::new(stream);
            let seen_slot = seen_slot.clone();
            let service = service_fn(move |req: Request<Incoming>| {
                let seen_slot = seen_slot.clone();
                async move {
                    let collected = req.into_body().collect().await.unwrap();
                    let req_trailers = collected.trailers().cloned();
                    let req_bytes = collected.to_bytes();
                    if let Some(tx) = seen_slot.lock().await.take() {
                        let _ = tx.send((req_bytes, req_trailers));
                    }

                    let mut resp_trailers = HeaderMap::new();
                    resp_trailers.insert(
                        HeaderName::from_static("x-resp-checksum"),
                        HeaderValue::from_static("def456"),
                    );
                    let resp_body = Body::new(DataAndTrailersBody::new(
                        Bytes::from_static(b"chunked-resp"),
                        resp_trailers,
                    ));
                    let mut resp = Response::new(resp_body);
                    resp.headers_mut()
                        .insert(TRAILER, HeaderValue::from_static("x-resp-checksum"));
                    Ok::<_, Infallible>(resp)
                }
            });
            let _ = http1::Builder::new().serve_connection(io, service).await;
        }
    });

    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    let mut req_trailers = HeaderMap::new();
    req_trailers.insert(
        HeaderName::from_static("x-req-checksum"),
        HeaderValue::from_static("abc123"),
    );
    let req = Request::builder()
        .method(Method::POST)
        .uri("/upload")
        .header(TRAILER, "x-req-checksum")
        .header(TE, "trailers")
        .body(Body::new(DataAndTrailersBody::new(
            Bytes::from_static(b"chunked-req"),
            req_trailers,
        )))
        .unwrap();

    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(TRAILER).unwrap(), "x-resp-checksum");

    let collected = resp.into_body().collect().await.unwrap();
    let resp_trailers = collected
        .trailers()
        .cloned()
        .expect("expected HTTP/1.1 chunked response trailers to survive proxy");
    assert_eq!(collected.to_bytes(), Bytes::from_static(b"chunked-resp"));
    assert_eq!(resp_trailers.get("x-resp-checksum").unwrap(), "def456");

    let (seen_body, seen_req_trailers) = seen_rx.await.unwrap();
    assert_eq!(seen_body, Bytes::from_static(b"chunked-req"));
    let seen_req_trailers =
        seen_req_trailers.expect("expected HTTP/1.1 chunked request trailers to reach upstream");
    assert_eq!(seen_req_trailers.get("x-req-checksum").unwrap(), "abc123");
}

#[tokio::test]
async fn sets_trusted_forwarded_proto_and_prevents_edge_spoofing() {
    let (seen_tx, mut seen_rx) = mpsc::channel::<HeaderMap>(8);
    let app = Router::new().route(
        "/check",
        get(move |headers: HeaderMap| {
            let seen_tx = seen_tx.clone();
            async move {
                let _ = seen_tx.send(headers).await;
                "ok"
            }
        }),
    );
    let addr = spawn_mock_server(app).await;

    // 1. Default edge mode (`trust_forwarded_headers = false`):
    //    Origin-form HTTP/1.1 request arriving on an HTTPS listener MUST emit
    //    `x-forwarded-proto: https`, and spoofed headers MUST be overwritten.
    let edge_proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let https_target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap())
        .with_listener_scheme(ListenerScheme::Https);

    let req = Request::builder()
        .method(Method::GET)
        .uri("/check")
        .header(HOST, "secure.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        edge_proxy.forward(req, &https_target).await.status(),
        StatusCode::OK
    );
    let headers = seen_rx.recv().await.unwrap();
    assert_eq!(headers.get("x-forwarded-proto").unwrap(), "https");
    assert_eq!(
        headers.get("x-forwarded-host").unwrap(),
        "secure.example.com"
    );

    // Absolute-form URI with `http://` scheme and spoofed `x-forwarded-*` headers
    // arriving on an HTTPS listener are overwritten from trusted listener metadata.
    let spoofed_req = Request::builder()
        .method(Method::GET)
        .uri("http://spoof-uri.example/check")
        .header(HOST, "secure.example.com")
        .header("x-forwarded-proto", "http")
        .header("x-forwarded-host", "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        edge_proxy
            .forward(spoofed_req, &https_target)
            .await
            .status(),
        StatusCode::OK
    );
    let headers = seen_rx.recv().await.unwrap();
    assert_eq!(headers.get("x-forwarded-proto").unwrap(), "https");
    assert_eq!(
        headers.get("x-forwarded-host").unwrap(),
        "secure.example.com"
    );

    // Spoofed `x-forwarded-host` is stripped even when no Host header is present.
    let no_host_spoof = Request::builder()
        .method(Method::GET)
        .uri("/check")
        .header("x-forwarded-host", "evil.example")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        edge_proxy
            .forward(no_host_spoof, &https_target)
            .await
            .status(),
        StatusCode::OK
    );
    let headers = seen_rx.recv().await.unwrap();
    assert_eq!(headers.get("x-forwarded-proto").unwrap(), "https");
    assert!(!headers.contains_key("x-forwarded-host"));

    // 2. Trusted-hop mode (`trust_forwarded_headers = true`):
    //    Upstream proxy's `x-forwarded-proto` and `x-forwarded-host` are preserved.
    let trusted_proxy = ServiceProxy::new(ServiceProxyConfig {
        trust_forwarded_headers: true,
        ..ServiceProxyConfig::default()
    })
    .unwrap();
    let http_target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap())
        .with_listener_scheme(ListenerScheme::Http);
    let trusted_req = Request::builder()
        .method(Method::GET)
        .uri("/check")
        .header(HOST, "internal.svc.local")
        .header("x-forwarded-proto", "https")
        .header("x-forwarded-host", "edge.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        trusted_proxy
            .forward(trusted_req, &http_target)
            .await
            .status(),
        StatusCode::OK
    );
    let headers = seen_rx.recv().await.unwrap();
    assert_eq!(headers.get("x-forwarded-proto").unwrap(), "https");
    assert_eq!(headers.get("x-forwarded-host").unwrap(), "edge.example.com");

    // In trusted mode, missing forwarded headers still fall back to the trusted listener scheme.
    let trusted_missing_req = Request::builder()
        .method(Method::GET)
        .uri("/check")
        .header(HOST, "direct.example.com")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        trusted_proxy
            .forward(trusted_missing_req, &https_target)
            .await
            .status(),
        StatusCode::OK
    );
    let headers = seen_rx.recv().await.unwrap();
    assert_eq!(headers.get("x-forwarded-proto").unwrap(), "https");
    assert_eq!(
        headers.get("x-forwarded-host").unwrap(),
        "direct.example.com"
    );
}

#[tokio::test]
async fn strips_response_smuggling_content_length_and_upstream_smg_error_code() {
    // Unit check: when both `transfer-encoding` and `content-length` are present,
    // both are dropped (RFC 9112 §6.3); `x-smg-error-code` and `te` are always dropped.
    let mut raw_headers = HeaderMap::new();
    raw_headers.insert(TRANSFER_ENCODING, HeaderValue::from_static("chunked"));
    raw_headers.insert(CONTENT_LENGTH, HeaderValue::from_static("999"));
    raw_headers.insert(
        HeaderName::from_static("x-smg-error-code"),
        HeaderValue::from_static("forged_by_upstream"),
    );
    raw_headers.insert(TE, HeaderValue::from_static("trailers"));
    raw_headers.insert(
        HeaderName::from_static("x-keep"),
        HeaderValue::from_static("preserved"),
    );

    let filtered = strip_response_hop_by_hop_headers(&raw_headers);
    assert!(!filtered.contains_key(TRANSFER_ENCODING));
    assert!(!filtered.contains_key(CONTENT_LENGTH));
    assert!(!filtered.contains_key(HEADER_X_SMG_ERROR_CODE));
    assert!(!filtered.contains_key(TE));
    assert_eq!(filtered.get("x-keep").unwrap(), "preserved");

    // When `transfer-encoding` is absent, `content-length` is preserved.
    let mut cl_only = HeaderMap::new();
    cl_only.insert(CONTENT_LENGTH, HeaderValue::from_static("42"));
    let cl_filtered = strip_response_hop_by_hop_headers(&cl_only);
    assert_eq!(cl_filtered.get(CONTENT_LENGTH).unwrap(), "42");

    // End-to-end check: generic Service backend cannot mint `X-SMG-Error-Code`.
    let app = Router::new().route(
        "/spoof",
        get(|| async {
            let mut resp = Response::new(Body::from("backend error"));
            *resp.status_mut() = StatusCode::BAD_GATEWAY;
            resp.headers_mut().insert(
                HeaderName::from_static("x-smg-error-code"),
                HeaderValue::from_static("upstream_forged_code"),
            );
            resp
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    let req = Request::builder()
        .uri("/spoof")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert!(
        !resp.headers().contains_key(HEADER_X_SMG_ERROR_CODE),
        "upstream must not mint X-SMG-Error-Code"
    );
    assert_eq!(extract_error_code_from_response(&resp), "");
}

#[tokio::test]
async fn applies_host_override_and_handles_ipv4_ipv6_fqdn_targets() {
    let (seen_tx, mut seen_rx) = mpsc::channel::<(String, String)>(2);
    let app = Router::new().route(
        "/v1/items",
        get(move |headers: HeaderMap| {
            let seen_tx = seen_tx.clone();
            async move {
                let host = headers
                    .get(HOST)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_owned();
                let xfh = headers
                    .get("x-forwarded-host")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_owned();
                let _ = seen_tx.send((host, xfh)).await;
                "ok"
            }
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();

    let mut target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());
    target.host_override = Some("logical.svc.cluster.local".to_owned());

    let req = Request::builder()
        .method(Method::GET)
        .uri("/v1/items?limit=5")
        .header(HOST, "public.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let (seen_host, seen_xfh) = seen_rx.recv().await.unwrap();
    assert_eq!(seen_host, "logical.svc.cluster.local");
    assert_eq!(seen_xfh, "public.example.com");

    // Verify URI building for IPv4, bracketed IPv6, FQDN, explicit path, and invalid targets.
    let incoming: Uri = "/v1/items?a=1".parse().unwrap();
    assert_eq!(
        build_upstream_uri(&Url::parse("http://10.0.0.5:8080").unwrap(), &incoming)
            .unwrap()
            .to_string(),
        "http://10.0.0.5:8080/v1/items?a=1"
    );
    assert_eq!(
        build_upstream_uri(&Url::parse("http://[fd00::1]:8080").unwrap(), &incoming)
            .unwrap()
            .to_string(),
        "http://[fd00::1]:8080/v1/items?a=1"
    );
    assert_eq!(
        build_upstream_uri(
            &Url::parse("https://svc.ns.svc.cluster.local:8443").unwrap(),
            &incoming
        )
        .unwrap()
        .to_string(),
        "https://svc.ns.svc.cluster.local:8443/v1/items?a=1"
    );
    assert_eq!(
        build_upstream_uri(
            &Url::parse("http://10.0.0.5:8080/rewritten").unwrap(),
            &incoming
        )
        .unwrap()
        .to_string(),
        "http://10.0.0.5:8080/rewritten?a=1"
    );
    assert!(build_upstream_uri(&Url::parse("file:///etc/passwd").unwrap(), &incoming).is_none());
    assert!(build_upstream_uri(
        &Url::parse("http://user:pass@10.0.0.5:8080").unwrap(),
        &incoming
    )
    .is_none());

    // Invalid Host header override fails closed with 502 and gateway error metadata.
    let mut bad_target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());
    bad_target.host_override = Some("bad\r\nhost".to_owned());
    let req = Request::builder()
        .uri("/v1/items")
        .body(Body::empty())
        .unwrap();
    let bad_resp = proxy.forward(req, &bad_target).await;
    assert_eq!(bad_resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        bad_resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "invalid_host_override"
    );
    assert_eq!(
        extract_error_code_from_response(&bad_resp),
        "invalid_host_override"
    );
}

#[tokio::test]
async fn attaches_gateway_error_code_metadata_on_proxy_errors() {
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let rx_slot = Arc::new(Mutex::new(Some(release_rx)));
    let app = Router::new().route(
        "/slow",
        get(move || {
            let rx_slot = rx_slot.clone();
            async move {
                if let Some(rx) = rx_slot.lock().await.take() {
                    let _ = rx.await;
                }
                "finally"
            }
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();

    // 1. 504 upstream_timeout
    let mut slow_target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());
    slow_target.timeout = Some(Duration::from_millis(50));
    let req = Request::builder().uri("/slow").body(Body::empty()).unwrap();
    let timeout_resp = proxy.forward(req, &slow_target).await;
    assert_eq!(timeout_resp.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        timeout_resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "upstream_timeout"
    );
    assert_eq!(
        extract_error_code_from_response(&timeout_resp),
        "upstream_timeout"
    );
    let body = timeout_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body, Bytes::from_static(b"upstream request timed out"));
    let _ = release_tx.send(());

    // 2. 502 upstream_unreachable
    let dead_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_addr = dead_listener.local_addr().unwrap();
    drop(dead_listener);

    let dead_target = ProxyTarget::new(Url::parse(&format!("http://{dead_addr}")).unwrap());
    let req = Request::builder()
        .uri("/anything")
        .body(Body::empty())
        .unwrap();
    let dead_resp = proxy.forward(req, &dead_target).await;
    assert_eq!(dead_resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        dead_resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "upstream_unreachable"
    );
    assert_eq!(
        extract_error_code_from_response(&dead_resp),
        "upstream_unreachable"
    );

    // 3. 502 invalid_upstream_target
    let invalid_target = ProxyTarget::new(Url::parse("file:///etc/passwd").unwrap());
    let req = Request::builder().uri("/bad").body(Body::empty()).unwrap();
    let invalid_resp = proxy.forward(req, &invalid_target).await;
    assert_eq!(invalid_resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        invalid_resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "invalid_upstream_target"
    );
    assert_eq!(
        extract_error_code_from_response(&invalid_resp),
        "invalid_upstream_target"
    );
}

#[test]
fn effective_timeout_treats_zero_as_disabled() {
    let default = Some(Duration::from_secs(30));
    assert_eq!(effective_timeout(None, default), default);
    assert_eq!(effective_timeout(None, None), None);
    assert_eq!(
        effective_timeout(Some(Duration::from_secs(5)), default),
        Some(Duration::from_secs(5))
    );
    assert_eq!(effective_timeout(Some(Duration::ZERO), default), None);
    assert_eq!(effective_timeout(None, Some(Duration::ZERO)), None);
}

#[tokio::test]
async fn zero_target_timeout_disables_config_default_timeout() {
    let app = Router::new().route(
        "/slow",
        get(|| async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            "finally"
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig {
        default_timeout: Some(Duration::from_millis(50)),
        ..ServiceProxyConfig::default()
    })
    .unwrap();
    let base = Url::parse(&format!("http://{addr}")).unwrap();

    let defaulted = ProxyTarget::new(base.clone());
    let req = Request::builder().uri("/slow").body(Body::empty()).unwrap();
    assert_eq!(
        proxy.forward(req, &defaulted).await.status(),
        StatusCode::GATEWAY_TIMEOUT
    );

    let mut disabled = ProxyTarget::new(base);
    disabled.timeout = Some(Duration::ZERO);
    let req = Request::builder().uri("/slow").body(Body::empty()).unwrap();
    let resp = proxy.forward(req, &disabled).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"finally")
    );
}

#[tokio::test]
async fn tls_client_fails_closed_on_plaintext_http_target() {
    install_crypto_provider();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_in_handler = hits.clone();
    let app = Router::new().route(
        "/secret",
        get(move || {
            let hits = hits_in_handler.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                "plaintext"
            }
        }),
    );
    let addr = spawn_mock_server(app).await;

    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(RootCertStore::empty())
            .with_no_client_auth(),
    );
    let proxy = ServiceProxy::with_tls_config(ServiceProxyConfig::default(), client_tls, None);
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    let req = Request::builder()
        .uri("/secret")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "upstream_unreachable"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "a TLS-configured client must never reach a plaintext upstream"
    );
}

#[tokio::test]
async fn custom_tls_client_verifies_fixed_server_name_and_never_follows_redirects() {
    install_crypto_provider();
    let (cert_der, key_der) = generate_self_signed_cert("backend.internal");

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![cert_der.clone()], key_der)
        .unwrap();
    server_tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let app = Router::new()
        .route("/ok", get(|| async { "secure-ok" }))
        .route(
            "/redirect",
            get(|| async {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = StatusCode::FOUND;
                resp.headers_mut().insert(
                    LOCATION,
                    HeaderValue::from_static("http://169.254.169.254/latest/meta-data/"),
                );
                resp
            }),
        );

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS upstream runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });

    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );

    let server_name = ServerName::try_from("backend.internal".to_owned()).unwrap();
    let proxy =
        ServiceProxy::with_tls_config(ServiceProxyConfig::default(), client_tls, Some(server_name));
    // Dial physical loopback IP while verifying TLS SNI/SAN against `backend.internal`.
    let target = ProxyTarget::new(Url::parse(&format!("https://{addr}")).unwrap());

    let req = Request::builder().uri("/ok").body(Body::empty()).unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"secure-ok")
    );

    // Custom TLS clients MUST also forward 3xx redirects verbatim and never follow them.
    let req = Request::builder()
        .uri("/redirect")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::FOUND);
    assert_eq!(
        resp.headers().get(LOCATION).unwrap(),
        "http://169.254.169.254/latest/meta-data/"
    );
}

#[tokio::test]
async fn propagates_upstream_mid_stream_truncation_as_body_error() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "raw TCP stub server lives for the duration of the unit test"
    )]
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buf = [0u8; 512];
            let _ = socket.read(&mut buf).await;
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n")
                .await;
            let _ = socket.flush().await;
            // Drop without sending terminating 0-length chunk.
        }
    });

    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());
    let req = Request::builder()
        .uri("/truncated")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);

    let mut stream = resp.into_body().into_data_stream();
    let mut got_hello = false;
    let mut saw_error = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(bytes) if bytes == Bytes::from_static(b"hello") => got_hello = true,
            Ok(_) => {}
            Err(_) => {
                saw_error = true;
                break;
            }
        }
    }
    assert!(got_hello, "expected initial chunk before truncation");
    assert!(saw_error, "expected stream error on truncated chunked body");
}

#[tokio::test]
async fn connect_timeout_bounds_stalled_tls_handshake() {
    install_crypto_provider();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (hold_tx, hold_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "stalled-TLS TCP stub lives for the duration of the unit test"
    )]
    tokio::spawn(async move {
        if let Ok((_socket, _)) = listener.accept().await {
            // Accept TCP but never answer the TLS ClientHello.
            let _ = hold_rx.await;
        }
    });

    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(RootCertStore::empty())
            .with_no_client_auth(),
    );
    // Keep `default_timeout = None` and `target.timeout = None` so only
    // `connect_timeout` can bound the stalled TLS handshake.
    let config = ServiceProxyConfig {
        default_timeout: None,
        connect_timeout: Duration::from_millis(120),
        ..ServiceProxyConfig::default()
    };
    let server_name = ServerName::try_from("stalled.internal".to_owned()).unwrap();
    let proxy = ServiceProxy::with_tls_config(config, client_tls, Some(server_name));
    let target = ProxyTarget::new(Url::parse(&format!("https://{addr}")).unwrap());

    let req = Request::builder().uri("/ping").body(Body::empty()).unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(5), proxy.forward(req, &target))
        .await
        .expect("connect_timeout must abort stalled TLS handshake rather than hang");

    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "upstream_timeout"
    );
    assert_eq!(extract_error_code_from_response(&resp), "upstream_timeout");
    let _ = hold_tx.send(());
}

#[test]
fn native_ca_load_failure_fails_closed_unless_fallback_enabled() {
    let default_cfg = ServiceProxyConfig::default();
    let err = build_default_connector_with(&default_cfg, || {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "configured SSL_CERT_FILE unreadable",
        ))
    })
    .expect_err("native CA loading failure must fail closed by default");
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);

    let fallback_cfg = ServiceProxyConfig {
        fallback_to_webpki_roots: true,
        ..ServiceProxyConfig::default()
    };
    let ok = build_default_connector_with(&fallback_cfg, || {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no native CA bundle in container",
        ))
    });
    assert!(
        ok.is_ok(),
        "explicit fallback_to_webpki_roots opt-in should permit WebPKI roots fallback"
    );
}

async fn spawn_h2c_authority_echo_server(
    label: &'static str,
) -> (
    SocketAddr,
    mpsc::UnboundedReceiver<(Option<String>, Option<String>, String)>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock h2c server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = listener.accept().await else {
                break;
            };
            let seen_tx = seen_tx.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection h2c handler runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                let io = TokioIo::new(socket);
                let service = service_fn(move |req: Request<Incoming>| {
                    let seen_tx = seen_tx.clone();
                    async move {
                        let authority = req.uri().authority().map(|a| a.as_str().to_owned());
                        let host_header = req
                            .headers()
                            .get(HOST)
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_owned);
                        let path = req
                            .uri()
                            .path_and_query()
                            .map(|pq| pq.as_str().to_owned())
                            .unwrap_or_default();
                        let _ = seen_tx.send((authority, host_header, path));
                        Ok::<_, Infallible>(Response::new(Body::from(label)))
                    }
                });
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await;
            });
        }
    });
    (addr, seen_rx)
}

#[tokio::test]
async fn http2_preserves_logical_authority_and_isolates_physical_endpoint_pools() {
    let (addr_a, mut seen_a) = spawn_h2c_authority_echo_server("pod-a").await;
    let (addr_b, mut seen_b) = spawn_h2c_authority_echo_server("pod-b").await;

    let config = ServiceProxyConfig::default();
    let h2_client = ServiceProxyClient::http2_prior_knowledge(&config).unwrap();
    let proxy = ServiceProxy::with_client(h2_client, config);

    // 1. `host_override` reaches Pod A as `:authority`, with no duplicate/conflicting `host` header.
    let mut target_a = ProxyTarget::new(Url::parse(&format!("http://{addr_a}")).unwrap());
    target_a.host_override = Some("virtual.svc.cluster.local".to_owned());
    let req = Request::builder()
        .uri("/v1/a")
        .header(HOST, "public.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target_a).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"pod-a")
    );
    assert_eq!(
        seen_a.recv().await.unwrap(),
        (
            Some("virtual.svc.cluster.local".to_owned()),
            None,
            "/v1/a".to_owned()
        )
    );

    // 2. Same logical `:authority` routed to Pod B through the SAME shared client
    //    must dial Pod B rather than reusing Pod A's pooled connection.
    let mut target_b = ProxyTarget::new(Url::parse(&format!("http://{addr_b}")).unwrap());
    target_b.host_override = Some("virtual.svc.cluster.local".to_owned());
    let req = Request::builder()
        .uri("/v1/b")
        .header(HOST, "public.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target_b).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"pod-b")
    );
    assert_eq!(
        seen_b.recv().await.unwrap(),
        (
            Some("virtual.svc.cluster.local".to_owned()),
            None,
            "/v1/b".to_owned()
        )
    );

    // 3. Incoming `Host` passthrough (without `host_override`) also becomes `:authority`.
    let target_a_passthrough = ProxyTarget::new(Url::parse(&format!("http://{addr_a}")).unwrap());
    let req = Request::builder()
        .uri("/v1/pass")
        .header(HOST, "passthrough.example.com:8443")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target_a_passthrough).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        seen_a.recv().await.unwrap(),
        (
            Some("passthrough.example.com:8443".to_owned()),
            None,
            "/v1/pass".to_owned()
        )
    );
}

#[tokio::test]
async fn https_alpn_h2_sends_logical_authority_while_verifying_fixed_tls_sni() {
    install_crypto_provider();
    let (cert_der, key_der) = generate_self_signed_cert("backend.internal");

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![cert_der.clone()], key_der)
        .unwrap();
    server_tls.alpn_protocols = vec![b"h2".to_vec()];
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let (seen_tx, mut seen_rx) =
        mpsc::unbounded_channel::<(Version, Option<String>, Option<String>)>();
    let app = Router::new().route(
        "/alpn",
        get(move |req: Request<Body>| {
            let seen_tx = seen_tx.clone();
            async move {
                let authority = req.uri().authority().map(|a| a.as_str().to_owned());
                let host_header = req
                    .headers()
                    .get(HOST)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let _ = seen_tx.send((req.version(), authority, host_header));
                "h2-tls-ok"
            }
        }),
    );

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS ALPN h2 upstream runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });

    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let server_name = ServerName::try_from("backend.internal".to_owned()).unwrap();
    let proxy =
        ServiceProxy::with_tls_config(ServiceProxyConfig::default(), client_tls, Some(server_name));

    let mut target = ProxyTarget::new(Url::parse(&format!("https://{addr}")).unwrap());
    target.host_override = Some("virtual.example.com".to_owned());
    let req = Request::builder()
        .uri("/alpn")
        .header(HOST, "client.example.com")
        .body(Body::empty())
        .unwrap();
    let resp = proxy.forward(req, &target).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"h2-tls-ok")
    );

    let (version, authority, host_header) = seen_rx.recv().await.unwrap();
    assert_eq!(version, Version::HTTP_2);
    assert_eq!(authority.as_deref(), Some("virtual.example.com"));
    assert_eq!(host_header, None);
}

#[tokio::test]
async fn many_distinct_hosts_share_single_physical_origin_pool() {
    // 1. HTTP/1.1: 25 distinct client `Host` headers to one physical backend
    //    must reuse the physical-origin keep-alive pool instead of opening one
    //    TCP connection per distinct Host.
    let h1_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h1_addr = h1_listener.local_addr().unwrap();
    let h1_accepts = Arc::new(AtomicUsize::new(0));
    let h1_accepts_srv = h1_accepts.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTP/1.1 keep-alive server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = h1_listener.accept().await else {
                break;
            };
            h1_accepts_srv.fetch_add(1, Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection HTTP/1.1 handler runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                let io = TokioIo::new(socket);
                let service = service_fn(|req: Request<Incoming>| async move {
                    let host = req
                        .headers()
                        .get(HOST)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("")
                        .to_owned();
                    Ok::<_, Infallible>(Response::new(Body::from(host)))
                });
                let _ = http1::Builder::new()
                    .keep_alive(true)
                    .serve_connection(io, service)
                    .await;
            });
        }
    });

    let h1_proxy = ServiceProxy::new(ServiceProxyConfig {
        pool_max_idle_per_host: Some(2),
        ..ServiceProxyConfig::default()
    })
    .unwrap();
    let h1_target = ProxyTarget::new(Url::parse(&format!("http://{h1_addr}")).unwrap());
    for i in 0..25 {
        let host = format!("tenant-{i}.example.com");
        let req = Request::builder()
            .uri("/echo")
            .header(HOST, host.as_str())
            .body(Body::empty())
            .unwrap();
        let resp = h1_proxy.forward(req, &h1_target).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body.as_ref(), host.as_bytes());
        tokio::task::yield_now().await;
    }
    let h1_conns = h1_accepts.load(Ordering::SeqCst);
    assert!(
        h1_conns <= 2,
        "25 distinct Hosts over HTTP/1.1 should share physical-origin pool (accepted {h1_conns} connections)"
    );

    // 2. HTTP/2 (`h2c`): 25 distinct client `Host` headers to one physical backend
    //    multiplex over a single TCP connection while each carries its own `:authority`.
    let h2_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h2_addr = h2_listener.local_addr().unwrap();
    let h2_accepts = Arc::new(AtomicUsize::new(0));
    let h2_accepts_srv = h2_accepts.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock h2c server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = h2_listener.accept().await else {
                break;
            };
            h2_accepts_srv.fetch_add(1, Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection h2c handler runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                let io = TokioIo::new(socket);
                let service = service_fn(|req: Request<Incoming>| async move {
                    let authority = req
                        .uri()
                        .authority()
                        .map(|a| a.as_str().to_owned())
                        .unwrap_or_default();
                    Ok::<_, Infallible>(Response::new(Body::from(authority)))
                });
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await;
            });
        }
    });

    let h2_cfg = ServiceProxyConfig {
        pool_max_idle_per_host: Some(1),
        ..ServiceProxyConfig::default()
    };
    let h2_client = ServiceProxyClient::http2_prior_knowledge(&h2_cfg).unwrap();
    let h2_proxy = ServiceProxy::with_client(h2_client, h2_cfg);
    let h2_target = ProxyTarget::new(Url::parse(&format!("http://{h2_addr}")).unwrap());
    for i in 0..25 {
        let host = format!("h2-tenant-{i}.example.com");
        let req = Request::builder()
            .uri("/echo")
            .header(HOST, host.as_str())
            .body(Body::empty())
            .unwrap();
        let resp = h2_proxy.forward(req, &h2_target).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body.as_ref(), host.as_bytes());
    }
    assert_eq!(
        h2_accepts.load(Ordering::SeqCst),
        1,
        "25 distinct Hosts over HTTP/2 must multiplex over 1 physical connection"
    );
}

#[tokio::test]
async fn malformed_client_host_returns_400_and_empty_host_falls_back() {
    let app = Router::new().route(
        "/host",
        get(|headers: HeaderMap| async move {
            headers
                .get(HOST)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_owned()
        }),
    );
    let addr = spawn_mock_server(app).await;
    let proxy = ServiceProxy::new(ServiceProxyConfig::default()).unwrap();
    let target = ProxyTarget::new(Url::parse(&format!("http://{addr}")).unwrap());

    // 1. Malformed client `Host` values (path chars, whitespace, obs-text, userinfo) -> 400.
    for raw in [
        b"a/b".as_slice(),
        b"a b".as_slice(),
        b"bad\x80host".as_slice(),
        b"user@example.com".as_slice(),
    ] {
        let req = Request::builder()
            .uri("/host")
            .header(HOST, HeaderValue::from_bytes(raw).unwrap())
            .body(Body::empty())
            .unwrap();
        let resp = proxy.forward(req, &target).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
            "invalid_host_header"
        );
        assert_eq!(
            extract_error_code_from_response(&resp),
            "invalid_host_header"
        );
    }

    // 2. Duplicate client `Host` headers -> 400.
    let mut dup_req = Request::builder().uri("/host").body(Body::empty()).unwrap();
    dup_req
        .headers_mut()
        .append(HOST, HeaderValue::from_static("a.example.com"));
    dup_req
        .headers_mut()
        .append(HOST, HeaderValue::from_static("b.example.com"));
    let dup_resp = proxy.forward(dup_req, &target).await;
    assert_eq!(dup_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_code_from_response(&dup_resp),
        "invalid_host_header"
    );

    // 3. RFC 9112 §3.2 empty `Host:` header falls back to physical target authority -> 200.
    let empty_host_req = Request::builder()
        .uri("/host")
        .header(HOST, HeaderValue::from_static(""))
        .body(Body::empty())
        .unwrap();
    let empty_resp = proxy.forward(empty_host_req, &target).await;
    assert_eq!(empty_resp.status(), StatusCode::OK);
    assert_eq!(
        empty_resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from(addr.to_string())
    );

    // 4. Invalid `Host` injected by route `HeaderMutations` stays 502 `invalid_host_override`.
    let mut mutated_target = target.clone();
    mutated_target
        .request_headers
        .set
        .push((HOST, HeaderValue::from_static("bad/filter-host")));
    let req = Request::builder()
        .uri("/host")
        .header(HOST, "good.example.com")
        .body(Body::empty())
        .unwrap();
    let filter_resp = proxy.forward(req, &mutated_target).await;
    assert_eq!(filter_resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        filter_resp.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
        "invalid_host_override"
    );
    assert_eq!(
        extract_error_code_from_response(&filter_resp),
        "invalid_host_override"
    );
}

fn spawn_tls_alpn_server(
    alpn: Vec<Vec<u8>>,
    app: Router,
) -> (SocketAddr, Arc<ClientConfig>, ServerName<'static>) {
    install_crypto_provider();
    let (cert_der, key_der) = generate_self_signed_cert("backend.internal");

    let mut server_tls = ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(vec![cert_der.clone()], key_der)
        .unwrap();
    server_tls.alpn_protocols = alpn;
    let rustls_config = RustlsConfig::from_config(Arc::new(server_tls));

    let std_listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let addr = std_listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let _ = axum_server::from_tcp_rustls(std_listener, rustls_config)
            .unwrap()
            .serve(app.into_make_service())
            .await;
    });

    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let server_name = ServerName::try_from("backend.internal".to_owned()).unwrap();
    (addr, client_tls, server_name)
}

#[tokio::test]
async fn concurrent_cold_http2_requests_coalesce_to_single_connection() {
    // 1. Cold 16-way concurrent HTTPS ALPN `h2` burst: delay the first
    //    connection's TLS handshake by 50 ms at a TCP front-door so all 15
    //    concurrent callers genuinely arrive while the cold TLS+H2 dial is in
    //    flight and coalesce onto 1 physical connection.
    let authority_app = Router::new().route(
        "/burst",
        get(|req: Request<Body>| async move {
            req.uri()
                .authority()
                .map(|a| a.as_str().to_owned())
                .unwrap_or_default()
        }),
    );
    let (real_tls_addr, client_tls, server_name) =
        spawn_tls_alpn_server(vec![b"h2".to_vec()], authority_app);

    let front_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let front_addr = front_listener.local_addr().unwrap();
    let https_accepts = Arc::new(AtomicUsize::new(0));
    let https_accepts_srv = https_accepts.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock TCP front-door runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((mut client_io, _)) = front_listener.accept().await else {
                break;
            };
            let n = https_accepts_srv.fetch_add(1, Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection TCP relay runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                if n == 0 {
                    // Delay TLS ServerHello so concurrent cold callers hit `DialClaim::Wait`.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                if let Ok(mut upstream_io) = TcpStream::connect(real_tls_addr).await {
                    let _ = tokio::io::copy_bidirectional(&mut client_io, &mut upstream_io).await;
                }
            });
        }
    });

    let cfg = ServiceProxyConfig::default();
    let tls_proxy =
        ServiceProxy::with_tls_config(cfg.clone(), client_tls.clone(), Some(server_name.clone()));
    let https_target = ProxyTarget::new(Url::parse(&format!("https://{front_addr}")).unwrap());

    let futs = (0..16).map(|i| {
        let proxy = tls_proxy.clone();
        let target = https_target.clone();
        async move {
            let host = format!("tls-burst-{i}.example.com");
            let req = Request::builder()
                .uri("/burst")
                .header(HOST, host.as_str())
                .body(Body::empty())
                .unwrap();
            let resp = proxy.forward(req, &target).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(body.as_ref(), host.as_bytes());
        }
    });
    futures_util::future::join_all(futs).await;
    assert_eq!(
        https_accepts.load(Ordering::SeqCst),
        1,
        "16 concurrent cold HTTPS ALPN h2 requests must coalesce onto 1 physical connection"
    );

    // 2. Cold 16-way concurrent h2c prior-knowledge burst also coalesces to 1 connection.
    let h2c_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h2c_addr = h2c_listener.local_addr().unwrap();
    let h2c_accepts = Arc::new(AtomicUsize::new(0));
    let h2c_accepts_srv = h2c_accepts.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock h2c server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = h2c_listener.accept().await else {
                break;
            };
            h2c_accepts_srv.fetch_add(1, Ordering::SeqCst);
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection h2c handler runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                let io = TokioIo::new(socket);
                let service = service_fn(|req: Request<Incoming>| async move {
                    let authority = req
                        .uri()
                        .authority()
                        .map(|a| a.as_str().to_owned())
                        .unwrap_or_default();
                    Ok::<_, Infallible>(Response::new(Body::from(authority)))
                });
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(io, service)
                    .await;
            });
        }
    });

    let h2_client = ServiceProxyClient::http2_prior_knowledge(&cfg).unwrap();
    let h2_proxy = ServiceProxy::with_client(h2_client, cfg.clone());
    let h2c_target = ProxyTarget::new(Url::parse(&format!("http://{h2c_addr}")).unwrap());

    let h2c_futs = (0..16).map(|i| {
        let proxy = h2_proxy.clone();
        let target = h2c_target.clone();
        async move {
            let host = format!("burst-{i}.example.com");
            let req = Request::builder()
                .uri("/burst")
                .header(HOST, host.as_str())
                .body(Body::empty())
                .unwrap();
            let resp = proxy.forward(req, &target).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(body.as_ref(), host.as_bytes());
        }
    });
    futures_util::future::join_all(h2c_futs).await;
    assert_eq!(
        h2c_accepts.load(Ordering::SeqCst),
        1,
        "16 concurrent cold h2c requests must coalesce onto 1 physical connection"
    );

    // 3. Cancellation safety + waiter re-coordination: stall connection 0
    //    mid-TLS-handshake (ClientHello never answered) so req1's short timeout
    //    genuinely drops `DialGuard`, then verify 8 concurrent waiters re-enter
    //    coordination and coalesce onto a SINGLE recovery connection (conn_seq == 2).
    let cancel_front = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cancel_addr = cancel_front.local_addr().unwrap();
    let conn_seq = Arc::new(AtomicUsize::new(0));
    let conn_seq_srv = conn_seq.clone();
    let conn0_accepted = Arc::new(Notify::new());
    let conn0_accepted_srv = conn0_accepted.clone();
    let (_hold_tx, hold_rx) = oneshot::channel::<()>();
    let hold_rx = Arc::new(Mutex::new(Some(hold_rx)));
    #[expect(
        clippy::disallowed_methods,
        reason = "mock TLS front-door runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((mut client_io, _)) = cancel_front.accept().await else {
                break;
            };
            let n = conn_seq_srv.fetch_add(1, Ordering::SeqCst);
            let conn0_accepted_srv = conn0_accepted_srv.clone();
            let hold_rx = hold_rx.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection TLS relay runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                if n == 0 {
                    // Signal that req1 is genuinely inside the TLS handshake,
                    // then stall without answering ClientHello until test end.
                    conn0_accepted_srv.notify_one();
                    if let Some(rx) = hold_rx.lock().await.take() {
                        let _ = rx.await;
                    }
                    drop(client_io);
                    return;
                }
                // Delay recovery handshake slightly so any uncoordinated waiter
                // would visibly open an extra connection.
                tokio::time::sleep(Duration::from_millis(80)).await;
                if let Ok(mut upstream_io) = TcpStream::connect(real_tls_addr).await {
                    let _ = tokio::io::copy_bidirectional(&mut client_io, &mut upstream_io).await;
                }
            });
        }
    });

    let cancel_proxy = ServiceProxy::with_tls_config(cfg, client_tls, Some(server_name));
    let mut short_target = ProxyTarget::new(Url::parse(&format!("https://{cancel_addr}")).unwrap());
    short_target.timeout = Some(Duration::from_millis(200));
    let long_target = ProxyTarget::new(Url::parse(&format!("https://{cancel_addr}")).unwrap());

    let req1 = Request::builder()
        .uri("/burst")
        .header(HOST, "cancelled.example.com")
        .body(Body::empty())
        .unwrap();
    let (resp1, waiter_results) = tokio::join!(cancel_proxy.forward(req1, &short_target), async {
        // Wait until req1 is blocked inside TLS handshake holding `DialGuard`.
        conn0_accepted.notified().await;
        let waiters = (0..8).map(|i| {
            let proxy = cancel_proxy.clone();
            let target = long_target.clone();
            async move {
                let host = format!("recovered-{i}.example.com");
                let req = Request::builder()
                    .uri("/burst")
                    .header(HOST, host.as_str())
                    .body(Body::empty())
                    .unwrap();
                let resp = proxy.forward(req, &target).await;
                let status = resp.status();
                let body = resp.into_body().collect().await.unwrap().to_bytes();
                (status, body, host)
            }
        });
        futures_util::future::join_all(waiters).await
    });
    assert_eq!(resp1.status(), StatusCode::GATEWAY_TIMEOUT);
    for (status, body, host) in waiter_results {
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), host.as_bytes());
    }
    assert_eq!(
        conn_seq.load(Ordering::SeqCst),
        2,
        "expected exactly 1 cancelled TLS dial + 1 coalesced recovery connection across all 8 waiters"
    );
}

#[tokio::test]
async fn coalesced_dial_failure_propagates_without_double_timeout_and_h1_skips_coalescing() {
    // 1. Real dial failure (`connect_timeout` on stalled TLS handshake) must
    //    propagate directly to coalesced waiters so they do not pay 2x `connect_timeout`.
    install_crypto_provider();
    let (cert_der, _) = generate_self_signed_cert("backend.internal");
    let mut roots = RootCertStore::empty();
    roots.add(cert_der).unwrap();
    let client_tls = Arc::new(
        ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth(),
    );
    let server_name = ServerName::try_from("backend.internal".to_owned()).unwrap();

    let blackhole = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let blackhole_addr = blackhole.local_addr().unwrap();
    let blackhole_accepts = Arc::new(AtomicUsize::new(0));
    let blackhole_accepts_srv = blackhole_accepts.clone();
    let conn0_accepted = Arc::new(Notify::new());
    let conn0_accepted_srv = conn0_accepted.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock blackhole TLS listener runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        let mut sockets = Vec::new();
        while let Ok((socket, _)) = blackhole.accept().await {
            let n = blackhole_accepts_srv.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                conn0_accepted_srv.notify_one();
            }
            sockets.push(socket);
        }
    });

    let cfg = ServiceProxyConfig {
        connect_timeout: Duration::from_millis(120),
        default_timeout: None,
        ..ServiceProxyConfig::default()
    };
    let blackhole_proxy = ServiceProxy::with_tls_config(cfg, client_tls, Some(server_name.clone()));
    let blackhole_target =
        ProxyTarget::new(Url::parse(&format!("https://{blackhole_addr}")).unwrap());

    let started = Instant::now();
    let req0 = Request::builder()
        .uri("/stall")
        .body(Body::empty())
        .unwrap();
    let (resp0, waiter_resps) =
        tokio::join!(blackhole_proxy.forward(req0, &blackhole_target), async {
            conn0_accepted.notified().await;
            let waiters = (0..3).map(|_| {
                let proxy = blackhole_proxy.clone();
                let target = blackhole_target.clone();
                async move {
                    let req = Request::builder()
                        .uri("/stall")
                        .body(Body::empty())
                        .unwrap();
                    proxy.forward(req, &target).await
                }
            });
            futures_util::future::join_all(waiters).await
        });
    let elapsed = started.elapsed();

    for resp in std::iter::once(resp0).chain(waiter_resps) {
        assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(extract_error_code_from_response(&resp), "upstream_timeout");
    }
    assert_eq!(
        blackhole_accepts.load(Ordering::SeqCst),
        1,
        "waiters must share the leader's connect_timeout error instead of redialing"
    );
    assert!(
        elapsed < Duration::from_millis(220),
        "coalesced waiters must not pay 2x connect_timeout (elapsed={elapsed:?})"
    );

    // 2. HTTPS backend that negotiates ALPN `http/1.1` only: after the first
    //    dial records `known_h1` (even when `Connection: close` leaves `h1_idle`
    //    empty), subsequent concurrent requests must dial in parallel rather
    //    than serializing behind a coalescing lock.
    let h1_app = Router::new().route(
        "/h1",
        get(|| async { (StatusCode::OK, [(CONNECTION, "close")], "h1-ok") }),
    );
    let (real_h1_addr, h1_client_tls, h1_server_name) =
        spawn_tls_alpn_server(vec![b"http/1.1".to_vec()], h1_app);

    let h1_front = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let h1_front_addr = h1_front.local_addr().unwrap();
    let h1_accepts = Arc::new(AtomicUsize::new(0));
    let h1_accepts_srv = h1_accepts.clone();
    // Connections 1..=4 must ALL arrive concurrently to pass the barrier.
    let parallel_barrier = Arc::new(Barrier::new(4));
    #[expect(
        clippy::disallowed_methods,
        reason = "mock HTTPS/1.1 front-door runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        loop {
            let Ok((mut client_io, _)) = h1_front.accept().await else {
                break;
            };
            let n = h1_accepts_srv.fetch_add(1, Ordering::SeqCst);
            let barrier = parallel_barrier.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "per-connection TCP relay runs for the duration of the unit test"
            )]
            tokio::spawn(async move {
                if (1..=4).contains(&n) {
                    barrier.wait().await;
                }
                if let Ok(mut upstream_io) = TcpStream::connect(real_h1_addr).await {
                    let _ = tokio::io::copy_bidirectional(&mut client_io, &mut upstream_io).await;
                }
            });
        }
    });

    let h1_proxy = ServiceProxy::with_tls_config(
        ServiceProxyConfig {
            connect_timeout: Duration::from_secs(2),
            ..ServiceProxyConfig::default()
        },
        h1_client_tls,
        Some(h1_server_name),
    );
    let mut h1_target = ProxyTarget::new(Url::parse(&format!("https://{h1_front_addr}")).unwrap());
    h1_target.timeout = Some(Duration::from_secs(3));

    // Warm-up request establishes ALPN `http/1.1` and closes (leaving `h1_idle` empty).
    let warm_req = Request::builder().uri("/h1").body(Body::empty()).unwrap();
    let warm_resp = h1_proxy.forward(warm_req, &h1_target).await;
    assert_eq!(warm_resp.status(), StatusCode::OK);
    assert_eq!(
        warm_resp.into_body().collect().await.unwrap().to_bytes(),
        Bytes::from_static(b"h1-ok")
    );

    // Next 4 concurrent requests MUST all dial in parallel to release `parallel_barrier`.
    let parallel_futs = (0..4).map(|_| {
        let proxy = h1_proxy.clone();
        let target = h1_target.clone();
        async move {
            let req = Request::builder().uri("/h1").body(Body::empty()).unwrap();
            let resp = proxy.forward(req, &target).await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.into_body().collect().await.unwrap().to_bytes(),
                Bytes::from_static(b"h1-ok")
            );
        }
    });
    futures_util::future::join_all(parallel_futs).await;
    assert_eq!(h1_accepts.load(Ordering::SeqCst), 5);
}
