#![expect(
    clippy::expect_used,
    reason = "integration test fixtures and assertions"
)]

use std::{
    io::Write,
    net::TcpListener,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use llm_multimodal::{
    MediaConnector, MediaConnectorConfig, MediaConnectorError, MediaFault, MediaFetchRetryConfig,
    MediaSource,
};

use crate::common;

#[derive(Clone)]
enum ResponseStep {
    Status { status: &'static str, body: Vec<u8> },
    Truncated { declared: usize, partial: Vec<u8> },
    Delayed { delay: Duration, body: Vec<u8> },
}

fn serve_sequence(steps: Vec<ResponseStep>) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_for_server = Arc::clone(&hits);
    thread::spawn(move || {
        for step in steps {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            hits_for_server.fetch_add(1, Ordering::SeqCst);
            thread::spawn(move || {
                common::read_head(&mut stream);
                match step {
                    ResponseStep::Status { status, body } => {
                        let headers = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/octet-stream\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(headers.as_bytes());
                        let _ = stream.write_all(&body);
                        let _ = stream.flush();
                    }
                    ResponseStep::Truncated { declared, partial } => {
                        let headers = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\
                             Content-Length: {declared}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(headers.as_bytes());
                        let _ = stream.write_all(&partial);
                        let _ = stream.flush();
                    }
                    ResponseStep::Delayed { delay, body } => {
                        thread::sleep(delay);
                        let headers = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\
                             Content-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(headers.as_bytes());
                        let _ = stream.write_all(&body);
                        let _ = stream.flush();
                    }
                }
            });
        }
    });
    (format!("http://127.0.0.1:{port}/media.bin"), hits)
}

fn loopback_connector(
    fetch_timeout: Duration,
    fetch_retry: MediaFetchRetryConfig,
) -> MediaConnector {
    MediaConnector::new(
        common::http_client_builder().no_proxy(),
        MediaConnectorConfig {
            allow_private_hosts: true,
            fetch_timeout,
            fetch_retry,
            ..MediaConnectorConfig::default()
        },
    )
    .expect("media connector")
}

fn fast_retry(max_retries: u32) -> MediaFetchRetryConfig {
    MediaFetchRetryConfig {
        max_retries,
        initial_backoff_ms: 1,
        max_backoff_ms: 5,
        backoff_multiplier: 1.5,
        jitter_factor: 0.0,
    }
}

#[tokio::test]
async fn default_config_does_not_retry_transient_failures() {
    assert_eq!(MediaConnectorConfig::default().fetch_retry.max_retries, 0);
    let (url, hits) = serve_sequence(vec![
        ResponseStep::Status {
            status: "503 Service Unavailable",
            body: b"busy".to_vec(),
        },
        ResponseStep::Status {
            status: "200 OK",
            body: b"recovered".to_vec(),
        },
    ]);
    let connector = loopback_connector(Duration::from_secs(5), MediaFetchRetryConfig::default());
    let err = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect_err("default config must not retry");
    assert_eq!(err.fault(), MediaFault::Transient, "{err}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn retries_transient_http_statuses_until_recovery() {
    for status in [
        "408 Request Timeout",
        "429 Too Many Requests",
        "500 Internal Server Error",
        "502 Bad Gateway",
        "503 Service Unavailable",
        "504 Gateway Timeout",
    ] {
        let (url, hits) = serve_sequence(vec![
            ResponseStep::Status {
                status,
                body: b"transient".to_vec(),
            },
            ResponseStep::Status {
                status,
                body: b"transient".to_vec(),
            },
            ResponseStep::Status {
                status: "200 OK",
                body: b"payload".to_vec(),
            },
        ]);
        let connector = loopback_connector(Duration::from_secs(5), fast_retry(2));
        let media = connector
            .fetch_image_bytes(MediaSource::Url(url.into()))
            .await
            .unwrap_or_else(|err| panic!("{status}: expected recovery, got {err}"));
        assert_eq!(media.bytes.as_ref(), b"payload", "{status}");
        assert_eq!(hits.load(Ordering::SeqCst), 3, "{status}");
    }
}

#[tokio::test]
async fn stops_after_max_retries_exhausted() {
    let (url, hits) = serve_sequence(vec![
        ResponseStep::Status {
            status: "503 Service Unavailable",
            body: b"busy".to_vec(),
        },
        ResponseStep::Status {
            status: "503 Service Unavailable",
            body: b"busy".to_vec(),
        },
        ResponseStep::Status {
            status: "503 Service Unavailable",
            body: b"busy".to_vec(),
        },
        ResponseStep::Status {
            status: "200 OK",
            body: b"too late".to_vec(),
        },
    ]);
    let connector = loopback_connector(Duration::from_secs(5), fast_retry(2));
    let err = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect_err("exhausted retries should fail");
    assert_eq!(err.fault(), MediaFault::Transient, "{err}");
    assert_eq!(hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn does_not_retry_client_4xx_errors() {
    for status in ["400 Bad Request", "403 Forbidden", "404 Not Found"] {
        let (url, hits) = serve_sequence(vec![
            ResponseStep::Status {
                status,
                body: b"client error".to_vec(),
            },
            ResponseStep::Status {
                status: "200 OK",
                body: b"should not be fetched".to_vec(),
            },
        ]);
        let connector = loopback_connector(Duration::from_secs(5), fast_retry(3));
        let err = connector
            .fetch_image_bytes(MediaSource::Url(url.into()))
            .await
            .expect_err("4xx must not retry");
        assert_eq!(err.fault(), MediaFault::Client, "{status}: {err}");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "{status}");
    }
}

#[tokio::test]
async fn does_not_retry_policy_refusals() {
    let (url, hits) = serve_sequence(vec![ResponseStep::Status {
        status: "200 OK",
        body: b"unreachable".to_vec(),
    }]);
    let connector = MediaConnector::new(
        common::http_client_builder().no_proxy(),
        MediaConnectorConfig {
            allow_private_hosts: false,
            fetch_timeout: Duration::from_secs(5),
            fetch_retry: fast_retry(3),
            ..MediaConnectorConfig::default()
        },
    )
    .expect("media connector");
    let err = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect_err("private host must be refused");
    assert!(
        matches!(err, MediaConnectorError::DisallowedAddress { .. }),
        "{err}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 0);
}

/// Each backoff is 10 s, so a fetch that ends sooner slept none of them, however slow the host is.
#[tokio::test]
async fn does_not_retry_refused_connections() {
    let refused = common::RefusedAddress::reserve();
    let url = format!("http://{}/media.bin", refused.addr());
    let backoff_ms = 10_000;
    let connector = loopback_connector(
        Duration::from_secs(5),
        MediaFetchRetryConfig {
            max_retries: 2,
            initial_backoff_ms: backoff_ms,
            max_backoff_ms: backoff_ms,
            backoff_multiplier: 1.5,
            jitter_factor: 0.0,
        },
    );
    let started = Instant::now();
    let err = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect_err("refused port must fail");
    let elapsed = started.elapsed();
    assert_eq!(err.fault(), MediaFault::Client, "{err}");
    assert!(
        elapsed < Duration::from_millis(backoff_ms),
        "refused connection must not sleep for retry backoff; elapsed={elapsed:?}"
    );
}

#[tokio::test]
async fn retries_per_attempt_timeout_until_recovery() {
    let (url, hits) = serve_sequence(vec![
        ResponseStep::Delayed {
            delay: Duration::from_millis(250),
            body: b"late".to_vec(),
        },
        ResponseStep::Status {
            status: "200 OK",
            body: b"on time".to_vec(),
        },
    ]);
    let connector = loopback_connector(Duration::from_millis(60), fast_retry(1));
    let media = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect("second attempt should recover after first timeout");
    assert_eq!(media.bytes.as_ref(), b"on time");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn retries_truncated_body_without_double_charging_byte_reservation() {
    let payload = vec![b'x'; 128];
    let (url, hits) = serve_sequence(vec![
        ResponseStep::Truncated {
            declared: payload.len(),
            partial: payload[..32].to_vec(),
        },
        ResponseStep::Status {
            status: "200 OK",
            body: payload.clone(),
        },
    ]);
    let charged = Arc::new(AtomicUsize::new(0));
    let charged_in_cb = Arc::clone(&charged);
    let connector = loopback_connector(Duration::from_secs(5), fast_retry(1))
        .with_byte_reservation(move |bytes| {
            let total = charged_in_cb.fetch_add(bytes, Ordering::SeqCst) + bytes;
            if total > 128 {
                Err(format!("exceeded budget: {total} > 128"))
            } else {
                Ok(())
            }
        });
    let media = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect("retry after truncated body must not double-charge reservation");
    assert_eq!(media.bytes.as_ref(), payload.as_slice());
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(charged.load(Ordering::SeqCst), 128);
}

#[test]
fn backoff_delay_respects_bounds_jitter_and_edge_cases() {
    let deterministic = MediaFetchRetryConfig {
        max_retries: 5,
        initial_backoff_ms: 50,
        max_backoff_ms: 200,
        backoff_multiplier: 1.5,
        jitter_factor: 0.0,
    };
    assert_eq!(deterministic.backoff_delay(0), Duration::from_millis(50));
    assert_eq!(deterministic.backoff_delay(1), Duration::from_millis(75));
    assert_eq!(deterministic.backoff_delay(2), Duration::from_millis(113));
    assert_eq!(deterministic.backoff_delay(3), Duration::from_millis(169));
    assert_eq!(deterministic.backoff_delay(4), Duration::from_millis(200));
    assert_eq!(
        deterministic.backoff_delay(u32::MAX),
        Duration::from_millis(200)
    );

    let jittered = MediaFetchRetryConfig {
        max_retries: 5,
        initial_backoff_ms: 100,
        max_backoff_ms: 150,
        backoff_multiplier: 2.0,
        jitter_factor: 0.2,
    };
    for _ in 0..64 {
        let d0 = jittered.backoff_delay(0);
        assert!(
            (Duration::from_millis(80)..=Duration::from_millis(120)).contains(&d0),
            "attempt 0 delay out of jitter range: {d0:?}"
        );
        let d1 = jittered.backoff_delay(1);
        assert!(
            (Duration::from_millis(120)..=Duration::from_millis(150)).contains(&d1),
            "attempt 1 delay must respect max_backoff_ms: {d1:?}"
        );
    }

    let degenerate = MediaFetchRetryConfig {
        max_retries: 2,
        initial_backoff_ms: 50,
        max_backoff_ms: 100,
        backoff_multiplier: f32::NAN,
        jitter_factor: f32::INFINITY,
    };
    assert_eq!(degenerate.backoff_delay(3), Duration::from_millis(50));

    let zero = MediaFetchRetryConfig {
        initial_backoff_ms: 0,
        ..MediaFetchRetryConfig::default()
    };
    assert_eq!(zero.backoff_delay(0), Duration::ZERO);
}
