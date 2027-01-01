use std::time::Duration;

use axum::{
    body::{Body, Bytes},
    http::{header::CONNECTION, Request as HttpRequest, StatusCode, Version},
    routing::get,
    Router,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};
use tower::ServiceExt;

use super::*;

fn routes(tracker: &Arc<InFlightRequestTracker>) -> Router {
    Router::new()
        .route("/never", get(std::future::pending::<StatusCode>))
        .route("/at-once", get(|| async { StatusCode::IM_A_TEAPOT }))
        .route(
            "/streamed",
            get(|| async {
                let chunks = futures_util::stream::iter([
                    Ok::<_, Infallible>(Bytes::from_static(b"chunk-1\n")),
                    Ok(Bytes::from_static(b"chunk-2\n")),
                ]);
                ([(CONNECTION, "keep-alive")], Body::from_stream(chunks))
            }),
        )
        .route(
            "/upgrade",
            get(|| async { (StatusCode::SWITCHING_PROTOCOLS, [(CONNECTION, "upgrade")]) }),
        )
        .layer(
            tower::ServiceBuilder::new()
                .layer(CloseOnDrainLayer::new(Arc::clone(tracker)))
                .layer(ShutdownNoticeLayer::new(Arc::clone(tracker))),
        )
}

async fn answer_of(app: Router, version: Version, path: &str) -> Response {
    let request = HttpRequest::builder()
        .version(version)
        .uri(path)
        .body(Body::empty())
        .unwrap();
    tokio::time::timeout(Duration::from_secs(1), app.oneshot(request))
        .await
        .expect("the request is answered without a wake")
        .unwrap()
}

#[tokio::test(start_paused = true)]
async fn a_request_that_parks_after_the_giving_up_is_answered_503() {
    let tracker = InFlightRequestTracker::new();
    tracker.give_up_drain();

    let response = answer_of(routes(&tracker), Version::HTTP_11, "/never").await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        response.headers().get(CONNECTION),
        Some(&HeaderValue::from_static("close"))
    );
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["code"], SERVER_SHUTTING_DOWN_CODE, "{body}");

    let h2 = answer_of(routes(&tracker), Version::HTTP_2, "/never").await;
    assert_eq!(h2.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(h2.headers().get(CONNECTION), None);
}

#[tokio::test(start_paused = true)]
async fn a_handlers_answer_wins_over_the_giving_up() {
    let tracker = InFlightRequestTracker::new();
    tracker.give_up_drain();

    let response = answer_of(routes(&tracker), Version::HTTP_11, "/at-once").await;

    assert_eq!(response.status(), StatusCode::IM_A_TEAPOT);
}

#[tokio::test]
async fn an_http1_answer_closes_its_connection_only_while_draining() {
    for (draining, version, path, connection) in [
        (false, Version::HTTP_11, "/at-once", None),
        (false, Version::HTTP_11, "/streamed", Some("keep-alive")),
        (true, Version::HTTP_11, "/at-once", Some("close")),
        (true, Version::HTTP_11, "/streamed", Some("close")),
        (true, Version::HTTP_10, "/at-once", Some("close")),
        (true, Version::HTTP_2, "/at-once", None),
        (true, Version::HTTP_11, "/upgrade", Some("upgrade")),
    ] {
        let tracker = InFlightRequestTracker::new();
        if draining {
            tracker.begin_drain();
        }
        let request = HttpRequest::builder()
            .version(version)
            .uri(path)
            .body(Body::empty())
            .unwrap();

        let response = routes(&tracker).oneshot(request).await.unwrap();

        let sent = response.headers().get(CONNECTION);
        assert_eq!(
            sent.map(|value| value.to_str().unwrap()),
            connection,
            "draining {draining}, {version:?} {path}"
        );
    }
}

#[tokio::test]
async fn a_kept_connection_ends_after_its_next_answer_while_new_ones_are_taken() {
    async fn ask(stream: &mut TcpStream, path: &str) -> String {
        let request = format!("GET {path} HTTP/1.1\r\nhost: gateway\r\n\r\n");
        tokio::time::timeout(Duration::from_secs(5), async {
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                head.push(stream.read_u8().await.expect("the gateway answers"));
            }
            String::from_utf8(head).unwrap()
        })
        .await
        .expect("the gateway answers in time")
    }

    let tracker = InFlightRequestTracker::new();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = routes(&tracker);
    #[expect(
        clippy::disallowed_methods,
        reason = "the server ends with the test's runtime"
    )]
    let _server = tokio::spawn(async move { axum::serve(listener, app).await });
    let mut kept = TcpStream::connect(address).await.unwrap();
    assert!(!ask(&mut kept, "/at-once")
        .await
        .contains("connection: close"));

    tracker.begin_drain();

    assert!(ask(&mut kept, "/at-once")
        .await
        .contains("connection: close"));
    let after = tokio::time::timeout(Duration::from_secs(5), kept.read(&mut [0])).await;
    assert_eq!(after.expect("the gateway ends the connection").unwrap(), 0);
    let mut fresh = TcpStream::connect(address).await.unwrap();
    assert!(ask(&mut fresh, "/at-once")
        .await
        .starts_with("HTTP/1.1 418"));

    let mut streamed = TcpStream::connect(address).await.unwrap();
    let head = ask(&mut streamed, "/streamed").await;
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(head.contains("connection: close"), "{head}");
    assert!(!head.contains("keep-alive"), "{head}");
    assert!(head.contains("transfer-encoding: chunked"), "{head}");
    let mut body = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), streamed.read_to_end(&mut body))
        .await
        .expect("the streamed answer reaches EOF in time")
        .unwrap();
    let body = String::from_utf8(body).unwrap();
    assert!(body.contains("chunk-1\n"), "{body}");
    assert!(body.contains("chunk-2\n"), "{body}");
    assert!(body.ends_with("0\r\n\r\n"), "{body}");
}
