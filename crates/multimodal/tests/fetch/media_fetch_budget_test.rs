#![allow(clippy::expect_used, clippy::print_stderr)]

use std::{
    io::Write,
    net::TcpListener,
    process::Stdio,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use llm_multimodal::{
    ImageFetchConfig, MediaConnector, MediaConnectorConfig, MediaConnectorError, MediaSource,
    Modality, VideoFetchConfig,
};
use tokio::process::Command;

use crate::common;

fn serve_once(
    body: Vec<u8>,
    content_type: &'static str,
    first: usize,
    pause: Duration,
    header_delay: Duration,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        common::read_head(&mut stream);
        thread::sleep(header_delay);
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }
        let first = first.min(body.len());
        if stream.write_all(&body[..first]).is_err() {
            return;
        }
        let _ = stream.flush();
        thread::sleep(pause);
        let _ = stream.write_all(&body[first..]);
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/media")
}

fn connector(config: MediaConnectorConfig) -> MediaConnector {
    MediaConnector::new(
        common::http_client_builder().no_proxy(),
        MediaConnectorConfig {
            allow_private_hosts: true,
            ..config
        },
    )
    .expect("media connector")
}

async fn tiny_clip() -> Option<Vec<u8>> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("clip.mp4");
    let status = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=10",
            "-t",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-y",
        ])
        .arg(&path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await
        .ok()?;
    if !status.success() {
        return None;
    }
    std::fs::read(&path).ok()
}

#[tokio::test]
async fn a_slow_video_completes_within_the_video_budget() {
    let Some(clip) = tiny_clip().await else {
        eprintln!("ffmpeg not available; skipping");
        return;
    };
    let pause = Duration::from_millis(2500);
    let url = serve_once(clip, "video/mp4", 512, pause, Duration::ZERO);
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(1),
        ..MediaConnectorConfig::default()
    });
    let started = Instant::now();
    let clip = connector
        .fetch_video(MediaSource::Url(url.into()), VideoFetchConfig::default())
        .await
        .expect("a video budget longer than the image budget covers a 2.5 s body");
    assert!(started.elapsed() >= pause, "{:?}", started.elapsed());
    assert!(!clip
        .materialized_frames()
        .expect("decoded frames")
        .is_empty());
}

#[tokio::test]
async fn a_stalled_body_fails_at_the_budget_naming_the_url() {
    let url = serve_once(
        vec![0u8; 8192],
        "image/png",
        1024,
        Duration::from_secs(30),
        Duration::ZERO,
    );
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(1),
        ..MediaConnectorConfig::default()
    });
    let started = Instant::now();
    let error = connector
        .fetch_image(
            MediaSource::Url(url.clone().into()),
            ImageFetchConfig::default(),
        )
        .await
        .expect_err("the body never completes");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    let message = error.to_string();
    assert!(
        message.contains(&url) && message.contains("timed out after 1s"),
        "{message}"
    );
}

#[tokio::test]
async fn late_headers_fail_at_the_budget_naming_the_url() {
    let url = serve_once(
        vec![0u8; 1024],
        "image/png",
        1024,
        Duration::ZERO,
        Duration::from_secs(30),
    );
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(1),
        ..MediaConnectorConfig::default()
    });
    let started = Instant::now();
    let error = connector
        .fetch_image(
            MediaSource::Url(url.clone().into()),
            ImageFetchConfig::default(),
        )
        .await
        .expect_err("the headers never come");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    let message = error.to_string();
    assert!(
        message.contains(&url) && message.contains("timed out after 1s"),
        "{message}"
    );
}

fn serve_chunked_once(chunks: Vec<Vec<u8>>, content_type: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        common::read_head(&mut stream);
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nTransfer-Encoding: chunked\r\n\
             Connection: close\r\n\r\n"
        );
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }
        for chunk in chunks {
            let head = format!("{:x}\r\n", chunk.len());
            if stream.write_all(head.as_bytes()).is_err()
                || stream.write_all(&chunk).is_err()
                || stream.write_all(b"\r\n").is_err()
            {
                return;
            }
            let _ = stream.flush();
        }
        let _ = stream.write_all(b"0\r\n\r\n");
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/media")
}

fn serve_redirect_bytes_once(location: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        common::read_head(&mut stream);
        let mut resp = b"HTTP/1.1 302 Found\r\nLocation: ".to_vec();
        resp.extend_from_slice(&location);
        resp.extend_from_slice(b"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let _ = stream.write_all(&resp);
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/redirect")
}

fn serve_redirect_once(location: String) -> String {
    serve_redirect_bytes_once(location.into_bytes())
}

fn serve_counting_target() -> (u16, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            common::read_head(&mut stream);
            seen.fetch_add(1, Ordering::SeqCst);
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
            let _ = stream.flush();
        }
    });
    (port, hits)
}

#[tokio::test]
async fn fetch_url_bytes_enforces_credentials_modality_and_byte_budget() {
    let connector = connector(MediaConnectorConfig::default());
    let parse_err = connector
        .fetch_url_bytes("not a url", Modality::Image, 1024)
        .await
        .expect_err("invalid url");
    assert!(matches!(parse_err, MediaConnectorError::InvalidUrl(_)));
    assert!(
        !parse_err
            .to_string()
            .contains("invalid media URL: invalid media URL"),
        "{parse_err}"
    );
    for (url, modality) in [
        ("http://user:pass@127.0.0.1:8080/a.png", Modality::Image),
        ("http://user@127.0.0.1:8080/a.png", Modality::Image),
        ("http://127.0.0.1:8080/a.wav", Modality::Audio),
    ] {
        let err = connector.fetch_url_bytes(url, modality, 1024).await;
        assert!(
            matches!(err, Err(MediaConnectorError::InvalidUrl(_))),
            "{url}: {err:?}"
        );
    }
    let cases = [
        (Modality::Image, "image/png"),
        (Modality::Video, "video/mp4"),
    ];
    for (modality, ct) in cases {
        let payload = vec![0xAB; 128];
        let ok_url = serve_once(payload.clone(), ct, 64, Duration::ZERO, Duration::ZERO);
        let bytes = connector
            .fetch_url_bytes(&ok_url, modality, 128)
            .await
            .expect("within budget");
        assert_eq!(bytes.as_ref(), payload.as_slice());

        let over_url = serve_once(vec![0xCD; 256], ct, 64, Duration::ZERO, Duration::ZERO);
        let err = connector.fetch_url_bytes(&over_url, modality, 128).await;
        assert!(
            matches!(err, Err(MediaConnectorError::PayloadTooLarge { .. })),
            "{modality}: {err:?}"
        );

        let chunked_over_url = serve_chunked_once(vec![vec![0xCD; 64]; 3], ct);
        let err = connector
            .fetch_url_bytes(&chunked_over_url, modality, 128)
            .await;
        assert!(
            matches!(err, Err(MediaConnectorError::PayloadTooLarge { .. })),
            "chunked {modality}: {err:?}"
        );
    }
}

#[tokio::test]
async fn fetch_url_bytes_rejects_credential_bearing_redirects() {
    let connector = connector(MediaConnectorConfig::default());
    let (target_port, hits) = serve_counting_target();
    for (location, expected_target) in [
        (
            format!("http://alice:topsecret@127.0.0.1:{target_port}/media"),
            format!("http://127.0.0.1:{target_port}/media"),
        ),
        (
            format!("http://alice@127.0.0.1:{target_port}/media"),
            format!("http://127.0.0.1:{target_port}/media"),
        ),
        (
            format!("http://:topsecret@127.0.0.1:{target_port}/media"),
            format!("http://127.0.0.1:{target_port}/media"),
        ),
        (
            format!("ftp://alice:topsecret@127.0.0.1:{target_port}/media"),
            format!("ftp://127.0.0.1:{target_port}/media"),
        ),
    ] {
        let redirect_url = serve_redirect_once(location.clone());
        let err = connector
            .fetch_url_bytes(&redirect_url, Modality::Image, 1024)
            .await
            .expect_err("redirect carrying credentials must be refused");
        match &err {
            MediaConnectorError::DisallowedRedirect { target, .. } => {
                assert_eq!(target, &expected_target, "{location}");
            }
            other => panic!("expected DisallowedRedirect for {location}, got {other:?}"),
        }
        let rendered = err.to_string();
        assert!(
            !rendered.contains("alice")
                && !rendered.contains("topsecret")
                && !rendered.contains('@'),
            "credentials leaked in error: {rendered}"
        );
    }
    for (label, location, expected_reason) in [
        (
            "malformed url with credentials",
            b"http://alice:topsecret@[invalid]/media".to_vec(),
            "the redirect location is not a URL",
        ),
        (
            "non-text header with credentials",
            b"http://alice:topsecret@127.0.0.1/media\xff".to_vec(),
            "the redirect location is not text",
        ),
    ] {
        let redirect_url = serve_redirect_bytes_once(location);
        let err = connector
            .fetch_url_bytes(&redirect_url, Modality::Image, 1024)
            .await
            .expect_err("malformed redirect must be refused");
        match &err {
            MediaConnectorError::DisallowedRedirect { target, reason, .. } => {
                assert_eq!(target, "<invalid redirect location>", "{label}");
                assert_eq!(reason, expected_reason, "{label}");
            }
            other => panic!("expected DisallowedRedirect for {label}, got {other:?}"),
        }
        let rendered = err.to_string();
        assert!(
            !rendered.contains("alice")
                && !rendered.contains("topsecret")
                && !rendered.contains('@'),
            "credentials leaked in error for {label}: {rendered}"
        );
    }
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "credential-bearing redirect targets must never be contacted"
    );
}
