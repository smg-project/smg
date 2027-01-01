use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use super::{parse_retry_after, query_url, Transport, MAX_RETRY_AFTER};
use crate::ClientConfig;

fn spawn_scripted_server(
    responses: Vec<&'static str>,
) -> (String, Arc<AtomicUsize>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    let handle = std::thread::spawn(move || {
        for raw in responses {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(raw.as_bytes());
            let _ = stream.flush();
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
async fn send_with_retry_handles_overflowing_retry_after_without_panicking() {
    let (base_url, hits, server) = spawn_scripted_server(vec![
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1e20\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
    ]);
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(2)).expect("transport");
    let resp = tokio::time::timeout(Duration::from_secs(5), transport.get("/test"))
        .await
        .expect("no hang")
        .expect("retry succeeds");
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.text().await.expect("body"), "ok");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.join().expect("server thread");
}

#[tokio::test]
async fn send_with_retry_handles_u32_max_retries_and_invalid_retry_after_values() {
    let (base_url, hits, server) = spawn_scripted_server(vec![
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: NaN\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
    ]);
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
    server.join().expect("server thread");
}

#[tokio::test]
async fn send_with_retry_stops_immediately_when_max_retries_is_zero() {
    let (base_url, hits, server) = spawn_scripted_server(vec![
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 5\r\nContent-Length: 4\r\nConnection: close\r\n\r\nwait",
    ]);
    let transport =
        Transport::new(&ClientConfig::new(base_url).with_max_retries(0)).expect("transport");
    let err = tokio::time::timeout(Duration::from_secs(1), transport.get("/test"))
        .await
        .expect("zero retries must not sleep on final attempt")
        .expect_err("zero retries must not retry 429");
    assert!(matches!(err, crate::SmgError::RateLimit { .. }), "{err:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    server.join().expect("server thread");
}

#[test]
fn parse_retry_after_rejects_invalid_values_and_clamps_large_durations() {
    let headers_with = |value: &str| {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after",
            reqwest::header::HeaderValue::from_str(value).unwrap(),
        );
        headers
    };

    assert_eq!(parse_retry_after(&reqwest::header::HeaderMap::new()), None);
    assert_eq!(parse_retry_after(&headers_with("0")), Some(Duration::ZERO));
    assert_eq!(
        parse_retry_after(&headers_with("1.5")),
        Some(Duration::from_millis(1500))
    );
    assert_eq!(
        parse_retry_after(&headers_with(" 2.5 ")),
        Some(Duration::from_millis(2500))
    );
    assert_eq!(
        parse_retry_after(&headers_with("3600")),
        Some(MAX_RETRY_AFTER)
    );

    for bad in ["1e20", "1e308", "NaN", "inf", "-inf", "-5", "abc", ""] {
        assert_eq!(parse_retry_after(&headers_with(bad)), None, "value={bad}");
    }
}
