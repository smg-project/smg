use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Instant,
};

use axum::{
    body::Bytes,
    http::{HeaderMap, StatusCode},
};
use str0m::{
    media::{Direction, MediaKind},
    net::Protocol,
    Candidate, RtcConfig,
};

use super::{parse_sdp, setup_and_spawn_bridge, validate_sdp, RealtimeRegistry};
use crate::test_support::{StubWorker, CREDENTIALED_WORKER_URL, MASKED_WORKER_URL};

#[test]
fn validate_sdp_rejects_non_v0() {
    assert!(validate_sdp(b"not-an-sdp-offer").is_err());
}

#[test]
fn validate_sdp_rejects_empty() {
    assert!(validate_sdp(b"").is_err());
}

fn audio_offer() -> String {
    let mut rtc = RtcConfig::new().build(Instant::now());
    let addr: SocketAddr = "127.0.0.1:50000".parse().unwrap();
    rtc.add_local_candidate(Candidate::host(addr, Protocol::Udp).unwrap());
    let mut api = rtc.sdp_api();
    api.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
    let (offer, _pending) = api.apply().unwrap();
    offer.to_sdp_string()
}

#[test]
fn validate_sdp_takes_an_offer_only_with_a_sha256_fingerprint() {
    let offer = audio_offer();
    let line = "a=fingerprint:sha-256 ";
    assert!(offer.contains(line), "{offer}");

    let capitals = offer.replace(line, "a=fingerprint:SHA-256 ");
    let sha1_beside = offer.replace(line, "a=fingerprint:sha-1 0A:0B\r\na=fingerprint:sha-256 ");
    for taken in [&offer, &capitals, &sha1_beside] {
        assert!(validate_sdp(taken.as_bytes()).is_ok(), "{taken}");
    }

    let sha1_alone = offer.replace(line, "a=fingerprint:sha-1 ");
    let refused = validate_sdp(sha1_alone.as_bytes()).expect_err("sha-1 alone is taken");
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
}

/// The parser reads the transport level first, so where session and transport levels name different
/// hashes only the sha-256 line is handed on.
#[test]
fn validate_sdp_hands_on_the_sha256_fingerprint_lines_alone() {
    let offer = audio_offer();
    let sha256 = offer
        .lines()
        .find(|line| line.starts_with("a=fingerprint:sha-256 "))
        .expect("a sha-256 line")
        .to_string();
    let sha1 = sha256.replacen("sha-256", "sha-1", 1);
    let bare: String = offer
        .split_inclusive('\n')
        .filter(|line| !line.starts_with("a=fingerprint:"))
        .collect();
    let mid = bare
        .lines()
        .find(|line| line.starts_with("a=mid:"))
        .expect("a media level");
    let first_media = bare.find("\r\nm=").expect("a media section") + 2;

    for (session, transport) in [(&sha256, &sha1), (&sha1, &sha256)] {
        let mut levels = bare.clone();
        levels.insert_str(first_media, &format!("{session}\r\n"));
        let levels = levels.replacen(mid, &format!("{mid}\r\n{transport}"), 1);
        let handed_on = validate_sdp(levels.as_bytes()).expect("a sha-256 line stands");
        assert!(!handed_on.contains("a=fingerprint:sha-1"), "{handed_on}");
        assert!(handed_on.contains(&sha256), "{handed_on}");
    }
}

#[test]
fn parse_sdp_requires_model() {
    let body = Bytes::from_static(b"v=0\r\n");
    assert!(parse_sdp(&body, "   ").is_err());
}

#[tracing_test::traced_test]
#[tokio::test]
async fn the_bridge_set_up_line_names_the_worker_masked() {
    let response = setup_and_spawn_bridge(
        &HeaderMap::new(),
        &audio_offer(),
        "m",
        None,
        "Bearer k",
        StubWorker::at(CREDENTIALED_WORKER_URL),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        None,
        Arc::new(RealtimeRegistry::new()),
        "direct SDP",
    )
    .await;

    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(response.status().is_server_error(), "{}", response.status());
    assert!(logs_contain("Creating WebRTC bridge"));
    assert!(logs_contain(&format!(
        "{MASKED_WORKER_URL}/v1/realtime/calls"
    )));
}
