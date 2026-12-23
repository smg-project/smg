use axum::{extract::WebSocketUpgrade, routing::any, Router};
use tokio::net::TcpListener;

use super::*;
use crate::test_support::realtime_frames::{
    DELTA_FRAME, ERROR_FRAME, PLAIN_ERROR_FRAME, RELAYED_ERROR_FRAME,
    RELAYED_TRANSCRIPTION_FAILED_FRAME, TRANSCRIPTION_FAILED_FRAME,
};

#[test]
fn an_error_event_loses_the_operators_identifiers_and_keeps_the_rest() {
    let relayed = relayed_text("s", ERROR_FRAME);
    assert!(!relayed.contains("org-abc123"), "{relayed}");
    assert!(!relayed.contains("proj_xyz789"), "{relayed}");
    assert_eq!(relayed, RELAYED_ERROR_FRAME);
}

#[test]
fn an_error_event_without_identifiers_goes_as_it_came() {
    assert_eq!(relayed_text("s", PLAIN_ERROR_FRAME), PLAIN_ERROR_FRAME);
}

#[test]
fn a_transcription_failure_loses_the_operators_identifiers_too() {
    let relayed = relayed_text("s", TRANSCRIPTION_FAILED_FRAME);
    assert!(!relayed.contains("org-abc123"), "{relayed}");
    assert!(!relayed.contains("proj_xyz789"), "{relayed}");
    assert_eq!(relayed, RELAYED_TRANSCRIPTION_FAILED_FRAME);
}

#[test]
fn every_other_frame_goes_as_it_came() {
    for frame in [
        DELTA_FRAME,
        r#"{"type":"session.created","event_id":"event_0","session":{"id":"sess_1"}}"#,
        r#"{"event_id":"event_9"}"#,
        "not json",
    ] {
        let relayed = relayed_text("s", frame);
        assert!(matches!(relayed, Cow::Borrowed(_)), "{frame}");
        assert_eq!(relayed, frame);
    }
}

#[tokio::test]
async fn the_proxy_relays_an_error_event_sanitized_and_every_other_frame_as_it_came() {
    const AUDIO: &[u8] = &[0x00, 0x7f, 0x80, 0xff];

    let upstream = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let upstream_url = format!(
        "ws://{}/v1/realtime",
        upstream.local_addr().expect("an address")
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the test's upstream ends with the test"
    )]
    let upstream = tokio::spawn(async move {
        let (stream, _) = upstream.accept().await.expect("a connection");
        let mut ws = tokio_tungstenite::accept_async(stream)
            .await
            .expect("a handshake");
        for frame in [
            TungsteniteMessage::Text(ERROR_FRAME.into()),
            TungsteniteMessage::Binary(AUDIO.into()),
            TungsteniteMessage::Text(TRANSCRIPTION_FAILED_FRAME.into()),
            TungsteniteMessage::Text(DELTA_FRAME.into()),
        ] {
            ws.send(frame).await.expect("a sent frame");
        }
        let _ = ws.close(None).await;
    });

    let registry = Arc::new(RealtimeRegistry::new());
    let app = Router::new().route(
        "/ws",
        any(move |ws: WebSocketUpgrade| {
            let registry = Arc::clone(&registry);
            let upstream_url = upstream_url.clone();
            async move {
                ws.on_upgrade(move |socket| async move {
                    let _ = run_ws_proxy(
                        socket,
                        &upstream_url,
                        "Bearer k",
                        registry,
                        "s".into(),
                        CancellationToken::new(),
                    )
                    .await;
                })
            }
        }),
    );
    let gateway = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let gateway_url = format!("ws://{}/ws", gateway.local_addr().expect("an address"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the test's gateway ends with the test"
    )]
    let gateway = tokio::spawn(async move {
        axum::serve(gateway, app).await.expect("a served gateway");
    });

    let (mut client, _) = tokio_tungstenite::connect_async(gateway_url)
        .await
        .expect("a connection");
    let mut frames = Vec::new();
    while let Some(frame) = client.next().await {
        match frame.expect("a frame") {
            TungsteniteMessage::Close(_) => break,
            frame => frames.push(frame),
        }
    }
    let [TungsteniteMessage::Text(error_event), TungsteniteMessage::Binary(audio), TungsteniteMessage::Text(failure), TungsteniteMessage::Text(delta)] =
        frames.as_slice()
    else {
        panic!("{frames:?}");
    };
    assert_eq!(error_event.as_str(), RELAYED_ERROR_FRAME);
    assert_eq!(audio.as_ref(), AUDIO);
    assert_eq!(failure.as_str(), RELAYED_TRANSCRIPTION_FAILED_FRAME);
    assert_eq!(delta.as_str(), DELTA_FRAME);

    gateway.abort();
    upstream.await.expect("the upstream sent its frames");
}
