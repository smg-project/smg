//! The fetch budgets of the media connector: a video fetched by URL has a
//! budget of its own, sized like the serving engine's own loader's (longer
//! than an image's), and a fetch that runs out of its budget fails at the
//! budget naming the URL and the budget, whether the headers or the body
//! were still outstanding. A body is held to the download cap as well.
#![allow(clippy::expect_used, clippy::print_stderr)]

use std::{
    io::Write,
    net::TcpListener,
    process::Stdio,
    thread,
    time::{Duration, Instant},
};

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use llm_multimodal::{
    ImageFetchConfig, MediaConnector, MediaConnectorConfig, MediaConnectorError, MediaSource,
    VideoFetchConfig,
};
use tokio::process::Command;

use crate::common;

/// One HTTP/1.1 response for the first connection: the headers after
/// `header_delay`, then `first` bytes of the body, then the rest after
/// `pause`. Returns the URL to fetch.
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

/// A connector over `config` that may fetch from these tests' loopback
/// origins (the address policy refuses them unless private media hosts are
/// allowed).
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

/// A short generated clip, or `None` where ffmpeg is not on PATH.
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

/// A clip whose body takes longer than the image budget still arrives: a
/// video is fetched under its own, longer budget.
#[tokio::test]
async fn a_slow_video_completes_within_the_video_budget() {
    let Some(clip) = tiny_clip().await else {
        eprintln!("ffmpeg not available; skipping");
        return;
    };
    let pause = Duration::from_millis(2500);
    let url = serve_once(clip, "video/mp4", 512, pause, Duration::ZERO);
    let connector = connector(MediaConnectorConfig {
        image_fetch_timeout: Duration::from_secs(1),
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

/// An image and an audio clip are fetched under budgets of their own: a body
/// that pauses past the audio budget still arrives as an image, and fails at
/// the audio budget as a clip.
#[tokio::test]
async fn image_and_audio_fetches_have_budgets_of_their_own() {
    let connector = connector(MediaConnectorConfig {
        image_fetch_timeout: Duration::from_secs(10),
        audio_fetch_timeout: Duration::from_secs(1),
        ..MediaConnectorConfig::default()
    });
    let body = vec![0u8; 8192];
    let pause = Duration::from_millis(2500);

    let url = serve_once(body.clone(), "image/png", 1024, pause, Duration::ZERO);
    let image = connector
        .fetch_image_bytes(MediaSource::Url(url.into()))
        .await
        .expect("the image arrives within its budget");
    assert_eq!(image.bytes.len(), body.len());

    let url = serve_once(body, "audio/wav", 1024, pause, Duration::ZERO);
    let error = connector
        .fetch_audio_bytes(MediaSource::Url(url.clone().into()))
        .await
        .expect_err("the clip does not arrive within its budget");
    let message = error.to_string();
    assert!(
        message.contains(&url) && message.contains("timed out after 1s"),
        "{message}"
    );
}

/// The download cap holds a body fetched by URL on top of its modality's
/// cap, and only such a body: the same bytes over the download cap arrive
/// from a data URL.
#[tokio::test]
async fn a_download_is_held_to_the_download_cap() {
    let connector = connector(MediaConnectorConfig {
        max_download_bytes: Some(1024),
        ..MediaConnectorConfig::default()
    });
    let body = vec![0u8; 2048];
    let url = serve_once(
        body.clone(),
        "audio/wav",
        2048,
        Duration::ZERO,
        Duration::ZERO,
    );
    let error = connector
        .fetch_audio_bytes(MediaSource::Url(url.into()))
        .await
        .expect_err("a body over the download cap");
    assert!(
        matches!(
            error,
            MediaConnectorError::PayloadTooLarge {
                media: "audio",
                limit: 1024
            }
        ),
        "{error}"
    );

    let data_url = format!("data:audio/wav;base64,{}", BASE64_STANDARD.encode(&body));
    let raw = connector
        .fetch_audio_bytes(MediaSource::DataUrl(data_url.into()))
        .await
        .expect("a data URL is no download");
    assert_eq!(raw.bytes.len(), body.len());
}

/// A body that stalls past the budget fails at the budget, promptly, with
/// the URL and the budget in the error.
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
        image_fetch_timeout: Duration::from_secs(1),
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

/// Headers that never come fail the same way.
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
        image_fetch_timeout: Duration::from_secs(1),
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
