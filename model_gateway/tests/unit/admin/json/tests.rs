use axum::{
    body::Body,
    http::{
        header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE},
        Request, StatusCode,
    },
    routing::post,
    Router,
};
use openai_protocol::{
    validated::{ValidatedJson, ValueBody},
    worker::{WorkerErrorResponse, WorkerSpec},
};
use tower::ServiceExt;

use super::*;

fn app() -> Router {
    Router::new()
        .route(
            "/workers",
            post(|AdminJson(_): AdminJson<WorkerSpec>| async { "ok" }),
        )
        .route(
            "/optional",
            post(|body: Option<AdminJson<WorkerSpec>>| async move {
                if body.is_some() {
                    "some"
                } else {
                    "none"
                }
            }),
        )
}

async fn send(body: &'static str, content_type: Option<&'static str>) -> (StatusCode, String) {
    send_to("/workers", body, content_type).await
}

async fn send_to(
    path: &'static str,
    body: &'static str,
    content_type: Option<&'static str>,
) -> (StatusCode, String) {
    let mut request = Request::builder().method("POST").uri(path);
    if let Some(content_type) = content_type {
        request = request.header(CONTENT_TYPE, content_type);
    }
    let response = app()
        .oneshot(request.body(Body::from(body)).expect("request"))
        .await
        .expect("response");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// The envelope of a refused body: `code` and `error`, the error naming
/// what was wrong.
fn envelope(body: &str, text: &str) -> WorkerErrorResponse {
    serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("{body}: not the control plane's envelope ({e}): {text}"))
}

/// The status, the `Accept-Encoding` header and the body of `body` posted
/// under the `Content-Encoding` fields `encodings`.
async fn send_encoded(
    path: &'static str,
    encodings: &[&'static str],
    content_type: Option<&'static str>,
    body: &'static [u8],
) -> (StatusCode, Option<String>, String) {
    let mut request = Request::builder().method("POST").uri(path);
    for encoding in encodings {
        request = request.header("content-encoding", *encoding);
    }
    if let Some(content_type) = content_type {
        request = request.header(CONTENT_TYPE, content_type);
    }
    let response = app()
        .oneshot(request.body(Body::from(body)).expect("request"))
        .await
        .expect("response");
    let status = response.status();
    let accept = response
        .headers()
        .get(ACCEPT_ENCODING)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    (status, accept, String::from_utf8_lossy(&bytes).into_owned())
}

/// A body under a `Content-Encoding` the gateway does not decode (any
/// coding but `gzip`, or more than one) is a 415 in the control plane's
/// envelope with `Accept-Encoding: identity`, on the plain and the optional
/// form alike and in whichever field of a repeated header the encoding
/// stands, before the body is read; `identity` is no encoding.
#[tokio::test]
async fn a_content_encoding_the_gateway_does_not_decode_is_a_415_on_both_forms() {
    for (path, encodings, named) in [
        ("/workers", &["br"][..], "br"),
        ("/optional", &["br"][..], "br"),
        ("/workers", &["identity", "br"][..], "br"),
        ("/workers", &["gzip", "br"][..], "`br` is not decoded"),
        (
            "/optional",
            &["gzip", "gzip"][..],
            "A body under more than one Content-Encoding is not decoded",
        ),
    ] {
        let (status, accept, text) =
            send_encoded(path, encodings, Some("application/json"), b"{}").await;
        assert_eq!(
            status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{path} {encodings:?}: {text}"
        );
        assert_eq!(accept.as_deref(), Some("identity"), "{path} {encodings:?}");
        let refusal = envelope(path, &text);
        assert_eq!(refusal.code, "UNSUPPORTED_MEDIA_TYPE", "{path}");
        assert!(refusal.error.contains(named), "{path}: {}", refusal.error);
    }
    let (status, accept, text) = send_encoded("/optional", &["identity"], None, b"{}").await;
    assert_eq!(
        (status, accept, text.as_str()),
        (StatusCode::OK, None, "none")
    );
}

/// `{"url":"grpc://w:1"}` as a gzip stream (`gzip -9n`).
const WORKER_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0x2a, 0x2d, 0xca, 0x51,
    0xb2, 0x52, 0x4a, 0x2f, 0x2a, 0x48, 0xb6, 0xd2, 0xd7, 0x2f, 0xb7, 0x32, 0x54, 0xaa, 0x05, 0x00,
    0x91, 0x36, 0x46, 0xe3, 0x14, 0x00, 0x00, 0x00,
];

/// A body under `gzip` alone is decoded and read on both forms as the
/// plain body is (the optional form reads no body without a `Content-Type`,
/// as it does for a plain one); a body that is not a gzip stream is a 400
/// in the control plane's envelope that says so.
#[tokio::test]
async fn a_gzip_body_is_read_on_both_forms_and_a_broken_one_is_a_400_in_the_envelope() {
    for (path, content_type, read) in [
        ("/workers", Some("application/json"), "ok"),
        ("/optional", Some("application/json"), "some"),
        ("/optional", None, "none"),
    ] {
        let (status, accept, text) = send_encoded(path, &["gzip"], content_type, WORKER_GZIP).await;
        assert_eq!(
            (status, accept, text.as_str()),
            (StatusCode::OK, None, read),
            "{path} {content_type:?}"
        );
    }
    for path in ["/workers", "/optional"] {
        let (status, accept, text) =
            send_encoded(path, &["gzip"], Some("application/json"), b"{}").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {text}");
        assert_eq!(accept, None, "{path}");
        let refusal = envelope(path, &text);
        assert_eq!(refusal.code, "BAD_REQUEST", "{path}");
        assert!(
            refusal.error.contains("not a valid gzip stream"),
            "{path}: {}",
            refusal.error
        );
    }
}

/// The optional form: no `Content-Type` is no body and the handler runs
/// without one; a body the type takes reaches it; a body the type does
/// not take, or one under another content type, is the same 400 in the
/// control plane's envelope as the plain form answers.
#[tokio::test]
async fn the_optional_form_reads_no_body_without_a_content_type_and_refuses_a_bad_one() {
    let (status, text) = send_to("/optional", "", None).await;
    assert_eq!((status, text.as_str()), (StatusCode::OK, "none"));
    let (status, text) = send_to(
        "/optional",
        r#"{"url":"grpc://w:1"}"#,
        Some("application/json"),
    )
    .await;
    assert_eq!((status, text.as_str()), (StatusCode::OK, "some"));
    for (body, content_type, detail) in [
        (r"[1, 2]", Some("application/json"), "invalid type"),
        (r"{not json", Some("application/json"), "syntax"),
        (
            r#"{"url":"grpc://w:1"}"#,
            Some("text/plain"),
            "Content-Type",
        ),
    ] {
        let (status, text) = send_to("/optional", body, content_type).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        let refusal = envelope(body, &text);
        assert_eq!(refusal.code, "BAD_REQUEST", "{body}");
        assert!(refusal.error.contains(detail), "{body}: {}", refusal.error);
    }
}

/// A body the type does not take (an unknown variant, a wrong type, a
/// negative or out-of-range integer, an array, broken JSON) is a 400 in
/// the control plane's envelope with the deserializer's reason; a body
/// the type takes reaches the handler.
#[tokio::test]
async fn a_body_the_type_does_not_take_is_a_400_in_the_control_plane_envelope() {
    for (body, detail) in [
        (
            r#"{"url":"grpc://w:1","worker_type":"bogus"}"#,
            "unknown variant `bogus`",
        ),
        (r#"{"url":"grpc://w:1","cost":"abc"}"#, "cost"),
        (r#"{"url":"grpc://w:1","priority":-1}"#, "priority"),
        (
            r#"{"url":"grpc://w:1","bootstrap_port":70000}"#,
            "bootstrap_port",
        ),
        (r"[1, 2]", "invalid type"),
        (r"{not json", "syntax"),
    ] {
        let (status, text) = send(body, Some("application/json")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {text}");
        let refusal = envelope(body, &text);
        assert_eq!(refusal.code, "BAD_REQUEST", "{body}");
        assert!(refusal.error.contains(detail), "{body}: {}", refusal.error);
    }
    let (status, text) = send(
        r#"{"url":"grpc://w:1","worker_type":"regular"}"#,
        Some("application/json"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
}

/// `refusal` renders a handler's own refusal in the same envelope.
#[tokio::test]
async fn a_handler_refusal_carries_the_status_the_code_and_the_reason() {
    let response = refusal(
        StatusCode::NOT_FOUND,
        "WORKER_NOT_FOUND",
        "no such worker".to_string(),
    );
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let refusal = envelope("refusal", &String::from_utf8_lossy(&bytes));
    assert_eq!(refusal.code, "WORKER_NOT_FOUND");
    assert_eq!(refusal.error, "no such worker");
}

/// A body without the JSON content type is refused in the same envelope.
#[tokio::test]
async fn a_body_without_the_json_content_type_is_a_400_in_the_envelope() {
    let body = r#"{"url":"grpc://w:1"}"#;
    let (status, text) = send(body, None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    let refusal = envelope(body, &text);
    assert_eq!(refusal.code, "BAD_REQUEST");
    assert!(refusal.error.contains("Content-Type"), "{}", refusal.error);
}

/// A chunked body under `gzip` whose wire crosses the payload limit before
/// its decoded bytes do (members that hold no byte) is the 413 of its plain
/// twin through both JSON extractors, behind the limit layers as the server
/// lays them: the decoding body hands the limit's error on at the depth the
/// extractors look for it.
#[tokio::test]
async fn a_gzip_wire_that_crosses_the_payload_limit_is_the_413_of_a_plain_body() {
    /// A gzip member that holds no byte (`gzip -9n` of nothing).
    const EMPTY_MEMBER: [u8; 20] = [
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x03, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    const LIMIT: usize = 64;
    let app = Router::new()
        .route(
            "/control",
            post(|AdminJson(_): AdminJson<serde_json::Value>| async { "ok" }),
        )
        .route(
            "/data",
            post(|ValidatedJson(_): ValidatedJson<ValueBody>| async { "ok" }),
        )
        .layer(crate::middleware::RequestBodyLimitLayer::new(LIMIT))
        .layer(axum::extract::DefaultBodyLimit::max(LIMIT));
    // Frames without a declared length: the limit meets them as they are read.
    let chunked = |uri: &str, frame: &'static [u8], gzip: bool| {
        let frames = vec![Ok::<_, std::convert::Infallible>(frame); 2 * LIMIT / frame.len()];
        let mut request = Request::builder()
            .method("POST")
            .uri(uri)
            .header(CONTENT_TYPE, "application/json");
        if gzip {
            request = request.header(CONTENT_ENCODING, "gzip");
        }
        request
            .body(Body::from_stream(futures_util::stream::iter(frames)))
            .unwrap_or_default()
    };
    for uri in ["/control", "/data"] {
        for (what, frame, gzip) in [
            ("a plain body", &b"                    "[..], false),
            ("a wire of empty members", &EMPTY_MEMBER[..], true),
        ] {
            let Ok(response) = app.clone().oneshot(chunked(uri, frame, gzip)).await;
            assert_eq!(
                response.status(),
                StatusCode::PAYLOAD_TOO_LARGE,
                "{uri}: {what}"
            );
        }
    }
}
