//! Every data-plane route accepting a JSON request body must read through
//! `ValidatedJson` and refuse malformed bodies and wrong `Content-Type` headers
//! in SMG's JSON error envelope with `X-SMG-Error-Code`, never plain text.

use std::collections::BTreeSet;

use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, Request, StatusCode},
};
use smg::routers::error::HEADER_X_SMG_ERROR_CODE;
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
    write_routes_in(between(
        SERVER_SOURCE,
        "let typed_routes = Router::new()",
        "let admin_routes = Router::new()",
    ))
}

fn concrete_path(template: &str) -> String {
    template.replace("{conversation_id}", "conv_missing")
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

/// Every `POST`/`PUT`/`PATCH` route registered on the data plane in
/// `build_apps` must be classified either as a JSON-body route checked by the
/// entry-check walk or as an explicit non-JSON write route.
#[test]
fn every_data_plane_write_route_in_server_is_classified() {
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

/// Every data-plane JSON-body route refuses malformed JSON and wrong
/// `Content-Type` with 400, `application/json`, `X-SMG-Error-Code`, and the
/// route family's JSON error envelope — never plain text.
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
                response_type.starts_with("application/json"),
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

            if matches!(template, "/v1/messages" | "/v1/messages/count_tokens") {
                assert_eq!(body["type"], "error", "{case}: {body}");
                assert!(body["request_id"].is_string(), "{case}: {body}");
            } else {
                assert_eq!(body["error"]["code"], expected_code, "{case}: {body}");
            }
        }
        verified += 1;
    }

    let pct = verified * 100 / total;
    eprintln!("RESULT data_plane_json_routes_verified={verified}/{total} pct={pct}");
    assert_eq!(verified, total);

    ctx.shutdown().await;
}
