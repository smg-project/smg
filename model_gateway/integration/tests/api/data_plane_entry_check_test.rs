//! Buffered data-plane JSON-body routes must read through `ValidatedJson` and
//! refuse malformed bodies and wrong `Content-Type` headers in SMG's JSON error
//! envelope with `X-SMG-Error-Code`, never plain text (streamed bodies bypass it).

use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::Poll,
};

use axum::{
    body::Body,
    http::{
        header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE},
        Request, StatusCode,
    },
};
use bytes::Bytes;
use smg::{config::RouterConfig, routers::error::HEADER_X_SMG_ERROR_CODE};
use tower::ServiceExt;

use crate::common::AppTestContext;

/// Every registered data-plane route accepting a JSON request body.
const DATA_PLANE_JSON_ROUTES: &[(&str, &str)] = &[
    // `typed_routes`
    ("POST", "/v1/responses"),
    ("POST", "/v1/conversations"),
    ("POST", "/v1/conversations/{conversation_id}"),
    ("POST", "/v1/conversations/{conversation_id}/items"),
    ("POST", "/generate"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/rerank"),
    ("POST", "/v1/rerank"),
    ("POST", "/v1/embeddings"),
    ("POST", "/v1/messages"),
    ("POST", "/v1/messages/count_tokens"),
    ("POST", "/v1/interactions"),
    ("POST", "/v1/classify"),
    ("POST", "/v1/decisions"),
    ("POST", "/v1/systemone"),
    // `plain_protected_routes`
    ("POST", "/v1/tokenize"),
    ("POST", "/v1/detokenize"),
    ("POST", "/v1/realtime/sessions"),
    ("POST", "/v1/realtime/client_secrets"),
    ("POST", "/v1/realtime/transcription_sessions"),
];

/// Registered data-plane write routes that do not accept a JSON request body.
const NON_JSON_DATA_PLANE_WRITE_ROUTES: &[(&str, &str)] = &[
    // Bodyless cancel action.
    ("POST", "/v1/responses/{response_id}/cancel"),
    // WebRTC SDP or multipart session upload.
    ("POST", "/v1/realtime/calls"),
    // Multipart audio upload.
    ("POST", "/v1/audio/transcriptions"),
];

const SERVER_SOURCE: &str = include_str!("../../../src/server.rs");

#[expect(
    clippy::panic,
    reason = "test helper: a missing router marker in server.rs is a test bug, named in the panic"
)]
fn between<'a>(source: &'a str, start_marker: &str, end_marker: &str) -> &'a str {
    let start = source
        .find(start_marker)
        .unwrap_or_else(|| panic!("the source has no {start_marker:?}"));
    let end = source[start..]
        .find(end_marker)
        .unwrap_or_else(|| panic!("the source has no {end_marker:?} after {start_marker:?}"));
    &source[start..start + end]
}

/// Ignore commented-out routes while preserving `//` inside string literals.
fn without_line_comments(source: &str) -> String {
    let mut kept = String::with_capacity(source.len());
    for line in source.lines() {
        let mut in_string = false;
        let mut escaped = false;
        let mut previous = None;
        let mut cut = line.len();
        for (at, c) in line.char_indices() {
            match c {
                '\\' if in_string && !escaped => {
                    escaped = true;
                    continue;
                }
                '"' if !escaped => in_string = !in_string,
                '/' if !in_string && previous == Some('/') => {
                    cut = at - 1;
                    break;
                }
                _ => {}
            }
            escaped = false;
            previous = Some(c);
        }
        kept.push_str(&line[..cut]);
        kept.push('\n');
    }
    kept
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a route call without a quoted path literal is a test bug"
)]
fn write_routes_in(region: &str) -> BTreeSet<(String, String)> {
    let mut routes = BTreeSet::new();
    let region = without_line_comments(region);
    for call in region.split(".route(").skip(1) {
        let path = call.split('"').nth(1).expect("a route call names its path");
        let builder = &call[call.find('"').map_or(0, |at| at + path.len() + 2)..];
        for method in ["post", "put", "patch"] {
            let registered = builder.match_indices(method).any(|(at, _)| {
                let before = builder[..at].chars().last();
                let after = builder[at + method.len()..].chars().next();
                after == Some('(') && !before.is_some_and(|c| c.is_alphanumeric() || c == '_')
            });
            if registered {
                routes.insert((method.to_uppercase(), path.to_string()));
            }
        }
    }
    routes
}

fn registered_data_plane_write_routes() -> BTreeSet<(String, String)> {
    let mut routes = write_routes_in(between(
        SERVER_SOURCE,
        "let typed_routes = Router::new()",
        "let admin_routes = Router::new()",
    ));
    routes.extend(write_routes_in(between(
        SERVER_SOURCE,
        "let data = Router::new()",
        ";",
    )));
    routes
}

fn data_router_merged_groups() -> Vec<String> {
    let data = without_line_comments(between(SERVER_SOURCE, "let data = Router::new()", ";"));
    data.split(".merge(")
        .skip(1)
        .filter_map(|group| group.split(')').next())
        .map(|group| group.trim().to_string())
        .collect()
}

fn media_type(content_type: &str) -> Option<&str> {
    content_type.split(';').next().map(str::trim)
}

fn concrete_path(template: &str) -> String {
    template
        .replace("{conversation_id}", "conv_missing")
        .replace("{response_id}", "resp_missing")
}

fn is_messages_route(template: &str) -> bool {
    template == "/v1/messages" || template.starts_with("/v1/messages/")
}

#[expect(
    clippy::expect_used,
    reason = "test helper: request construction and in-process router response reading must succeed"
)]
async fn send_probe(
    app: &axum::Router,
    method: &str,
    uri: &str,
    content_type: &str,
    body: &'static str,
) -> (StatusCode, String, Option<String>, serde_json::Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header(CONTENT_TYPE, content_type)
        .body(Body::from(body))
        .expect("probe request builds");
    let (status, response_content_type, _, error_code, parsed) = send_raw_probe(app, request).await;
    (status, response_content_type, error_code, parsed)
}

#[test]
fn a_commented_write_route_is_ignored_and_quoted_slashes_stay() {
    let region = r#"
        Router::new()
            // .route("/retired", post(handler))
            .route("/live", get(handler).post(handler)) // .route("/noted", put(handler))
            .route("/paths//doubled", patch(handler))
            .route("/read_only", get(handler).delete(handler))
    "#;
    let route = |method: &str, path: &str| (method.to_string(), path.to_string());
    assert_eq!(
        write_routes_in(region),
        BTreeSet::from([route("PATCH", "/paths//doubled"), route("POST", "/live"),])
    );
}

/// Every `.route(...)` `POST`/`PUT`/`PATCH` in the scanned `build_apps` window
/// (`typed_routes`..`public_routes` plus `data` assembly) must be classified,
/// and `data` may only merge groups defined inside that window.
#[test]
fn every_data_plane_write_route_in_server_is_classified() {
    assert_eq!(
        data_router_merged_groups(),
        [
            "protected_routes",
            "realtime_routes",
            "multipart_upload_routes",
            "public_routes",
        ],
        "every group merged into `data` must be defined between the scanned markers"
    );

    let registered = registered_data_plane_write_routes();
    let json_routes: BTreeSet<(String, String)> = DATA_PLANE_JSON_ROUTES
        .iter()
        .map(|(method, path)| ((*method).to_string(), (*path).to_string()))
        .collect();
    let non_json_routes: BTreeSet<(String, String)> = NON_JSON_DATA_PLANE_WRITE_ROUTES
        .iter()
        .map(|(method, path)| ((*method).to_string(), (*path).to_string()))
        .collect();

    assert_eq!(
        json_routes.len(),
        DATA_PLANE_JSON_ROUTES.len(),
        "DATA_PLANE_JSON_ROUTES contains duplicate entries"
    );
    assert_eq!(
        non_json_routes.len(),
        NON_JSON_DATA_PLANE_WRITE_ROUTES.len(),
        "NON_JSON_DATA_PLANE_WRITE_ROUTES contains duplicate entries"
    );

    let overlap: Vec<_> = json_routes.intersection(&non_json_routes).collect();
    assert!(
        overlap.is_empty(),
        "routes listed as both JSON and non-JSON: {overlap:?}"
    );

    let classified: BTreeSet<_> = json_routes.union(&non_json_routes).cloned().collect();
    let unclassified: Vec<_> = registered.difference(&classified).collect();
    assert!(
        unclassified.is_empty(),
        "data-plane write routes in server.rs missing from DATA_PLANE_JSON_ROUTES or NON_JSON_DATA_PLANE_WRITE_ROUTES: {unclassified:?}"
    );
    let stale: Vec<_> = classified.difference(&registered).collect();
    assert!(
        stale.is_empty(),
        "classified routes no longer registered on the data plane in server.rs: {stale:?}"
    );
}

/// Every buffered data-plane JSON-body route refuses malformed JSON and wrong
/// `Content-Type` with 400, `application/json`, `X-SMG-Error-Code`, and its
/// family's JSON error envelope (streamed bodies on streamable routes bypass it).
#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "prints the route-walk RESULT summary line when run with --nocapture"
)]
async fn every_data_plane_json_route_refuses_malformed_body_and_wrong_content_type_in_the_envelope()
{
    let ctx = AppTestContext::new(vec![]).await;
    let app = ctx.create_app();

    let total = DATA_PLANE_JSON_ROUTES.len();
    let mut verified = 0usize;

    for &(method, template) in DATA_PLANE_JSON_ROUTES {
        let uri = concrete_path(template);
        for (label, content_type, payload, expected_code) in [
            ("malformed_json", "application/json", "{bad", "invalid_json"),
            ("wrong_content_type", "text/plain", "{}", "json_parse_error"),
        ] {
            let case = format!("{method} {uri} ({label})");
            let (status, response_type, error_code, body) =
                send_probe(&app, method, &uri, content_type, payload).await;

            assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {body}");
            assert!(
                media_type(&response_type)
                    .is_some_and(|mt| mt.eq_ignore_ascii_case("application/json")),
                "{case}: expected application/json, got {response_type:?} ({body})"
            );
            assert_eq!(
                error_code.as_deref(),
                Some(expected_code),
                "{case}: expected {HEADER_X_SMG_ERROR_CODE}={expected_code}, got {error_code:?} ({body})"
            );
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "{case}: {body}"
            );
            assert!(body["error"]["message"].is_string(), "{case}: {body}");

            if is_messages_route(template) {
                assert_eq!(body["type"], "error", "{case}: {body}");
                assert!(body["request_id"].is_string(), "{case}: {body}");
            } else {
                assert_eq!(body["error"]["code"], expected_code, "{case}: {body}");
            }
        }
        verified += 1;
    }

    for &(method, template) in NON_JSON_DATA_PLANE_WRITE_ROUTES {
        let uri = concrete_path(template);
        let case = format!("{method} {uri} (non_json_allowlist)");
        let (_status, response_type, error_code, body) =
            send_probe(&app, method, &uri, "application/json", "{bad").await;
        assert!(
            !media_type(&response_type).is_some_and(|mt| mt.eq_ignore_ascii_case("text/plain")),
            "{case}: non-JSON route returned text/plain ({body})"
        );
        assert!(
            !matches!(
                error_code.as_deref(),
                Some("invalid_json" | "json_parse_error")
            ),
            "{case}: allowlisted non-JSON route returned JSON extractor code {error_code:?} ({body})"
        );
    }

    let pct = verified * 100 / total;
    eprintln!("RESULT data_plane_json_routes_verified={verified}/{total} pct={pct}");

    ctx.shutdown().await;
}

#[expect(
    clippy::expect_used,
    reason = "test helper: in-process router request and body reading must succeed"
)]
async fn send_raw_probe(
    app: &axum::Router,
    request: Request<Body>,
) -> (
    StatusCode,
    String,
    Option<String>,
    Option<String>,
    serde_json::Value,
) {
    let response = app
        .clone()
        .oneshot(request)
        .await
        .expect("in-process router answers");
    let status = response.status();
    let response_content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let accept_encoding = response
        .headers()
        .get(ACCEPT_ENCODING)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let error_code = response
        .headers()
        .get(HEADER_X_SMG_ERROR_CODE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body reads");
    let parsed = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| serde_json::json!({"not_json": String::from_utf8_lossy(&bytes)}));
    (
        status,
        response_content_type,
        accept_encoding,
        error_code,
        parsed,
    )
}

/// Every buffered data-plane JSON-body route holds the five entry-check
/// refusal classes in its family's JSON error envelope. A declared length
/// over the limit is refused at the edge before routing; streamed bodies on
/// streamable routes bypass the extractor.
#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "prints the matrix RESULT summary line when run with --nocapture"
)]
async fn every_data_plane_json_route_holds_five_entry_check_refusal_classes_in_the_envelope() {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        .port(3002)
        .max_payload_size(64)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    let app = ctx.create_app();

    let oversized = format!("{{\"model\":\"{}\"}}", "x".repeat(128));
    let total = DATA_PLANE_JSON_ROUTES.len();
    let mut verified = 0usize;

    for &(method, template) in DATA_PLANE_JSON_ROUTES {
        let uri = concrete_path(template);
        let is_messages = is_messages_route(template);
        let cl_polled = Arc::new(AtomicBool::new(false));
        let cl_polled_flag = Arc::clone(&cl_polled);
        let unpolled_body = Body::from_stream(futures::stream::poll_fn(move |_| {
            cl_polled_flag.store(true, Ordering::Relaxed);
            Poll::Ready(Some(Err::<Bytes, _>(std::io::Error::other(
                "body polled past declared Content-Length",
            ))))
        }));
        let probes = [
            (
                "malformed_json",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from("{bad"))
                    .expect("probe request builds"),
                StatusCode::BAD_REQUEST,
                None,
                "invalid_json",
                "invalid_request_error",
            ),
            (
                "wrong_content_type",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "text/plain")
                    .body(Body::from("{}"))
                    .expect("probe request builds"),
                StatusCode::BAD_REQUEST,
                None,
                "json_parse_error",
                "invalid_request_error",
            ),
            (
                "unsupported_content_encoding",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_ENCODING, "br")
                    .body(Body::from("{}"))
                    .expect("probe request builds"),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                Some("identity"),
                "json_parse_error",
                "invalid_request_error",
            ),
            (
                "corrupt_gzip",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_ENCODING, "gzip")
                    .body(Body::from("not-a-gzip-stream"))
                    .expect("probe request builds"),
                StatusCode::BAD_REQUEST,
                None,
                "json_parse_error",
                "invalid_request_error",
            ),
            (
                "oversized_body_chunked",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(oversized.clone()))
                    .expect("probe request builds"),
                StatusCode::PAYLOAD_TOO_LARGE,
                None,
                "request_body_too_large",
                if is_messages {
                    "request_too_large"
                } else {
                    "invalid_request_error"
                },
            ),
            (
                "oversized_body_content_length",
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_LENGTH, oversized.len().to_string())
                    .body(unpolled_body)
                    .expect("probe request builds"),
                StatusCode::PAYLOAD_TOO_LARGE,
                None,
                "request_body_too_large",
                if is_messages {
                    "request_too_large"
                } else {
                    "invalid_request_error"
                },
            ),
        ];

        for (label, request, expected_status, expected_ae, expected_code, expected_type) in probes {
            let case = format!("{method} {uri} ({label})");
            let (status, response_type, accept_encoding, error_code, body) =
                send_raw_probe(&app, request).await;

            assert_eq!(status, expected_status, "{case}: {body}");
            assert!(
                media_type(&response_type)
                    .is_some_and(|mt| mt.eq_ignore_ascii_case("application/json")),
                "{case}: expected application/json, got {response_type:?} ({body})"
            );
            assert_eq!(
                accept_encoding.as_deref(),
                expected_ae,
                "{case}: expected Accept-Encoding={expected_ae:?}, got {accept_encoding:?}"
            );
            assert_eq!(
                error_code.as_deref(),
                Some(expected_code),
                "{case}: expected {HEADER_X_SMG_ERROR_CODE}={expected_code}, got {error_code:?} ({body})"
            );
            assert_eq!(body["error"]["type"], expected_type, "{case}: {body}");
            assert!(body["error"]["message"].is_string(), "{case}: {body}");

            if is_messages {
                assert_eq!(body["type"], "error", "{case}: {body}");
                assert!(body["request_id"].is_string(), "{case}: {body}");
            } else {
                assert_eq!(body["error"]["code"], expected_code, "{case}: {body}");
            }
        }
        assert!(
            !cl_polled.load(Ordering::Relaxed),
            "{method} {uri} (oversized_body_content_length): body was polled despite oversized Content-Length"
        );
        verified += 1;
    }

    let pct = verified * 100 / total;
    eprintln!("RESULT data_plane_entry_check_matrix_verified={verified}/{total} pct={pct}");

    ctx.shutdown().await;
}
