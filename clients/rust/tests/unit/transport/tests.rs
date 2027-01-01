use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{parse_retry_after, query_url, RetryAfter, Transport, MAX_RETRY_AFTER};
use crate::ClientConfig;

async fn spawn_scripted_server(
    responses: Vec<Option<&'static str>>,
) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    #[expect(
        clippy::disallowed_methods,
        reason = "test loopback server handle is awaited or aborted before test exit"
    )]
    let handle = tokio::spawn(async move {
        for maybe_raw in responses {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf).await;
            if let Some(raw) = maybe_raw {
                let _ = stream.write_all(raw.as_bytes()).await;
                let _ = stream.flush().await;
                let _ = stream.shutdown().await;
            } else {
                // Hold the socket open until the client closes it on timeout.
                let _ = stream.read(&mut buf).await;
            }
        }
    });
    (format!("http://{addr}"), hits, handle)
}

#[test]
fn the_query_url_names_each_pair_in_order_and_encodes_the_values() {
    let url = query_url(
        "http://gateway.test/v1/responses/resp_1/input_items",
        &[
            ("limit", "2".to_string()),
            ("after", "msg 3".to_string()),
            ("include", "a".to_string()),
            ("include", "b".to_string()),
        ],
    )
    .expect("a well-formed url");
    assert_eq!(
        url.as_str(),
        "http://gateway.test/v1/responses/resp_1/input_items?limit=2&after=msg+3&include=a&include=b"
    );
}

#[tokio::test]
async fn send_with_retry_fails_fast_when_retry_after_exceeds_cap() {
    for (raw, expect_rate_limit) in [
        (
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 301\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
            true,
        ),
        (
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3600\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
            true,
        ),
        (
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1e20\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
            true,
        ),
        (
            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 3600\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
            false,
        ),
    ] {
        let (base_url, hits, server) = spawn_scripted_server(vec![Some(raw)]).await;
        let transport =
            Transport::new(&ClientConfig::new(base_url).with_max_retries(2)).expect("transport");
        let err = tokio::time::timeout(Duration::from_secs(2), transport.get("/test"))
            .await
            .expect("TooLong Retry-After must return immediately without sleeping")
            .expect_err("Retry-After above cap must return original HTTP error");
        if expect_rate_limit {
            assert!(
                matches!(err, crate::SmgError::RateLimit { status: 429, .. }),
                "{err:?}"
            );
        } else {
            assert!(
                matches!(err, crate::SmgError::Server { status: 503, .. }),
                "{err:?}"
            );
        }
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        server.await.expect("server task");
    }
}

#[tokio::test]
async fn send_with_retry_honors_valid_retry_after_on_429_and_503() {
    let (base_url, hits, server) = spawn_scripted_server(vec![
        Some("HTTP/1.1 429 Too Many Requests\r\nRetry-After: 180\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait"),
        Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"),
    ])
    .await;
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(2)).expect("transport");
    let wait_res = tokio::time::timeout(Duration::from_millis(150), transport.get("/test")).await;
    assert!(
        wait_res.is_err(),
        "180s Retry-After must wait rather than failing fast or retrying early"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    server.abort();

    let (base_url, hits, server) = spawn_scripted_server(vec![
        Some("HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0.2\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy"),
        Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"),
    ])
    .await;
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(2)).expect("transport");
    let resp = tokio::time::timeout(Duration::from_secs(3), transport.get("/test"))
        .await
        .expect("503 retry completes promptly")
        .expect("503 retry succeeds");
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.expect("body"), "ok");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.await.expect("server task");
}

#[tokio::test]
async fn send_with_retry_handles_u32_max_retries_and_invalid_retry_after_values() {
    let (base_url, hits, server) = spawn_scripted_server(vec![
        Some("HTTP/1.1 429 Too Many Requests\r\nRetry-After: NaN\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait"),
        Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"),
    ])
    .await;
    let transport = Transport::new(
        &ClientConfig::new(base_url)
            .with_max_retries(u32::MAX)
            .with_timeout(Duration::from_secs(5)),
    )
    .expect("transport");
    let resp = tokio::time::timeout(Duration::from_secs(5), transport.get("/test"))
        .await
        .expect("no hang")
        .expect("retry succeeds");
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.expect("body"), "ok");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.await.expect("server task");
}

#[tokio::test]
async fn send_with_retry_stops_immediately_when_max_retries_is_zero() {
    let (base_url, hits, server) = spawn_scripted_server(vec![Some(
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 5\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
    )])
    .await;
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(0)).expect("transport");
    let err = tokio::time::timeout(Duration::from_secs(1), transport.get("/test"))
        .await
        .expect("zero retries must not sleep on final attempt")
        .expect_err("zero retries must not retry 429");
    assert!(matches!(err, crate::SmgError::RateLimit { .. }), "{err:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    server.await.expect("server task");
}

#[tokio::test]
async fn send_with_retry_respects_max_retries_on_timeout_errors() {
    let (base_url, hits, server) = spawn_scripted_server(vec![None]).await;
    let transport = Transport::new(
        &ClientConfig::new(base_url)
            .with_max_retries(0)
            .with_timeout(Duration::from_millis(80)),
    )
    .expect("transport");
    let err = tokio::time::timeout(Duration::from_millis(300), transport.get("/test"))
        .await
        .expect("zero retries must not sleep backoff after final timeout")
        .expect_err("zero retries must fail on timeout");
    assert!(matches!(err, crate::SmgError::Connection(_)), "{err:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    server.await.expect("server task");

    let (base_url, hits, server) = spawn_scripted_server(vec![
        Some("NOT_HTTP\r\n\r\n"),
        Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"),
    ])
    .await;
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(1)).expect("transport");
    let err = tokio::time::timeout(Duration::from_secs(2), transport.get("/test"))
        .await
        .expect("non-retryable parse error fails fast")
        .expect_err("non-retryable transport error must not retry");
    assert!(matches!(err, crate::SmgError::Connection(_)), "{err:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    server.abort();

    let (base_url, hits, server) = spawn_scripted_server(vec![
        None,
        Some("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"),
    ])
    .await;
    let transport = Transport::new(
        &ClientConfig::new(base_url)
            .with_max_retries(1)
            .with_timeout(Duration::from_millis(80)),
    )
    .expect("transport");
    let resp = tokio::time::timeout(Duration::from_secs(5), transport.get("/test"))
        .await
        .expect("timeout retry completes")
        .expect("second attempt succeeds");
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.await.expect("server task");
}

#[test]
fn parse_retry_after_distinguishes_absent_valid_and_too_long_monotonically() {
    let headers_with = |value: &str| {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after",
            reqwest::header::HeaderValue::from_str(value).unwrap(),
        );
        headers
    };

    assert_eq!(
        parse_retry_after(&reqwest::header::HeaderMap::new()),
        RetryAfter::Absent
    );
    assert_eq!(
        parse_retry_after(&headers_with("0")),
        RetryAfter::Wait(Duration::ZERO)
    );
    assert_eq!(
        parse_retry_after(&headers_with("1.5")),
        RetryAfter::Wait(Duration::from_millis(1500))
    );
    assert_eq!(
        parse_retry_after(&headers_with(" 2.5 ")),
        RetryAfter::Wait(Duration::from_millis(2500))
    );
    assert_eq!(
        parse_retry_after(&headers_with("180")),
        RetryAfter::Wait(Duration::from_secs(180))
    );
    assert_eq!(
        parse_retry_after(&headers_with("236")),
        RetryAfter::Wait(Duration::from_secs(236))
    );
    assert_eq!(
        parse_retry_after(&headers_with("300")),
        RetryAfter::Wait(MAX_RETRY_AFTER)
    );

    for too_long in ["300.001", "301", "3600", "1e20", "1e308"] {
        assert_eq!(
            parse_retry_after(&headers_with(too_long)),
            RetryAfter::TooLong,
            "value={too_long}"
        );
    }

    for absent in ["NaN", "inf", "-inf", "-5", "abc", ""] {
        assert_eq!(
            parse_retry_after(&headers_with(absent)),
            RetryAfter::Absent,
            "value={absent}"
        );
    }
}
