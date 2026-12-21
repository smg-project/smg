//! Buffered data-plane JSON-body routes must read through `ValidatedJson` and
//! refuse malformed bodies and wrong `Content-Type` headers in SMG's JSON error
//! envelope with `X-SMG-Error-Code`, never plain text (streamed bodies bypass it).

use std::{
    collections::{BTreeMap, BTreeSet},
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

const DATA_PLANE_PATH_ROUTES: &[(&str, &str)] = &[
    ("GET", "/v1/models/{*id}"),
    ("GET", "/v1/responses/{response_id}"),
    ("POST", "/v1/responses/{response_id}/cancel"),
    ("DELETE", "/v1/responses/{response_id}"),
    ("GET", "/v1/responses/{response_id}/input_items"),
    ("GET", "/v1/conversations/{conversation_id}"),
    ("POST", "/v1/conversations/{conversation_id}"),
    ("DELETE", "/v1/conversations/{conversation_id}"),
    ("GET", "/v1/conversations/{conversation_id}/items"),
    ("POST", "/v1/conversations/{conversation_id}/items"),
    ("GET", "/v1/conversations/{conversation_id}/items/{item_id}"),
    (
        "DELETE",
        "/v1/conversations/{conversation_id}/items/{item_id}",
    ),
];

struct QueryProbe {
    method: &'static str,
    template: &'static str,
    query: &'static str,
    code: &'static str,
    param: Option<&'static str>,
    emits_header: bool,
}

const DATA_PLANE_QUERY_ROUTES: &[QueryProbe] = &[
    QueryProbe {
        method: "GET",
        template: "/v1/responses/{response_id}",
        query: "stream=true",
        code: "invalid_query_parameter",
        param: None,
        emits_header: true,
    },
    QueryProbe {
        method: "GET",
        template: "/v1/responses/{response_id}/input_items",
        query: "limit=-1",
        code: "invalid_query_parameter",
        param: None,
        emits_header: true,
    },
    QueryProbe {
        method: "GET",
        template: "/v1/conversations/{conversation_id}/items",
        query: "limit=-1",
        code: "invalid_value",
        param: Some("limit"),
        emits_header: true,
    },
    QueryProbe {
        method: "GET",
        template: "/v1/conversations/{conversation_id}/items/{item_id}",
        query: "include[]=bogus",
        code: "invalid_value",
        param: Some("include[0]"),
        emits_header: false,
    },
    QueryProbe {
        method: "GET",
        template: "/v1/models",
        query: "include_external=bogus",
        code: "invalid_query_parameter",
        param: None,
        emits_header: true,
    },
    QueryProbe {
        method: "GET",
        template: "/v1/realtime",
        query: "model=a&model=b",
        code: "invalid_value",
        param: None,
        emits_header: true,
    },
    QueryProbe {
        method: "POST",
        template: "/v1/realtime/calls",
        query: "model=a&model=b",
        code: "invalid_value",
        param: None,
        emits_header: true,
    },
];

const DATA_PLANE_ADMIN_QUERY_ROUTES: &[(&str, &str, &str)] = &[("GET", "/loads", "origin=bogus")];

struct MultipartProbe {
    method: &'static str,
    template: &'static str,
    query: Option<&'static str>,
    content_type: &'static str,
    body: &'static str,
}

const DATA_PLANE_MULTIPART_ROUTES: &[MultipartProbe] = &[
    MultipartProbe {
        method: "POST",
        template: "/v1/audio/transcriptions",
        query: None,
        content_type: "application/json",
        body: "{bad",
    },
    MultipartProbe {
        method: "POST",
        template: "/v1/realtime/calls",
        query: Some("model=test"),
        content_type: "multipart/form-data",
        body: "",
    },
];

const DATA_PLANE_UNWALKED_ALLOWLIST: &[(&str, &str)] = &[
    // Bodyless probe and server-info GET routes with no input extractors.
    ("GET", "/liveness"),
    ("GET", "/readiness"),
    ("GET", "/health"),
    ("GET", "/health_generate"),
    ("GET", "/engine_metrics"),
    ("GET", "/get_model_info"),
    ("GET", "/get_server_info"),
    // Conditional WebSocket upgrade, mounted only with `enable_responses_websocket`.
    ("GET", "/v1/responses"),
];

const GZIP_MALFORMED_JSON: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xab, 0x4e, 0x4a, 0x4c, 0x01, 0x00,
    0x68, 0x18, 0x10, 0xe0, 0x04, 0x00, 0x00, 0x00,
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
fn routes_in(region: &str, methods: &[&str]) -> BTreeSet<(String, String)> {
    let mut routes = BTreeSet::new();
    let region = without_line_comments(region);
    for call in region.split(".route(").skip(1) {
        let path = call.split('"').nth(1).expect("a route call names its path");
        let builder = &call[call.find('"').map_or(0, |at| at + path.len() + 2)..];
        for &method in methods {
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

fn write_routes_in(region: &str) -> BTreeSet<(String, String)> {
    routes_in(region, &["post", "put", "patch"])
}

fn registered_data_plane_routes_for(methods: &[&str]) -> BTreeSet<(String, String)> {
    let mut routes = routes_in(
        between(
            SERVER_SOURCE,
            "let typed_routes = Router::new()",
            "let admin_routes = Router::new()",
        ),
        methods,
    );
    routes.extend(routes_in(
        between(SERVER_SOURCE, "let data = Router::new()", ";"),
        methods,
    ));
    routes
}

fn registered_data_plane_write_routes() -> BTreeSet<(String, String)> {
    registered_data_plane_routes_for(&["post", "put", "patch"])
}

fn all_data_plane_input_routes() -> BTreeSet<(&'static str, &'static str)> {
    DATA_PLANE_JSON_ROUTES
        .iter()
        .chain(DATA_PLANE_PATH_ROUTES)
        .copied()
        .chain(
            DATA_PLANE_QUERY_ROUTES
                .iter()
                .map(|q| (q.method, q.template)),
        )
        .chain(
            DATA_PLANE_ADMIN_QUERY_ROUTES
                .iter()
                .map(|&(m, p, _)| (m, p)),
        )
        .chain(
            DATA_PLANE_MULTIPART_ROUTES
                .iter()
                .map(|m| (m.method, m.template)),
        )
        .collect()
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
        .replace("{item_id}", "item_missing")
        .replace("{*id}", "model_missing")
}

fn path_slots(template: &str) -> Vec<&str> {
    template
        .split('{')
        .skip(1)
        .filter_map(|part| part.split('}').next())
        .map(|slot| slot.strip_prefix('*').unwrap_or(slot))
        .collect()
}

fn path_with_bad_slot(template: &str, slot: &str) -> String {
    let with_bad = template
        .replace(&format!("{{*{slot}}}"), "%ff")
        .replace(&format!("{{{slot}}}"), "%ff");
    assert_ne!(
        with_bad, template,
        "slot {slot:?} not found in template {template:?}"
    );
    concrete_path(&with_bad)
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
    assert_eq!(
        routes_in(region, &["get", "post", "put", "patch", "delete"]),
        BTreeSet::from([
            route("DELETE", "/read_only"),
            route("GET", "/live"),
            route("GET", "/read_only"),
            route("PATCH", "/paths//doubled"),
            route("POST", "/live"),
        ])
    );
}

#[test]
fn every_data_plane_route_in_server_is_classified() {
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

    let check_unique = |name: &str, items: &[(&str, &str)]| -> BTreeSet<(String, String)> {
        let set: BTreeSet<_> = items
            .iter()
            .map(|&(m, p)| (m.to_string(), p.to_string()))
            .collect();
        assert_eq!(set.len(), items.len(), "{name} contains duplicate entries");
        set
    };
    let path_routes = check_unique("DATA_PLANE_PATH_ROUTES", DATA_PLANE_PATH_ROUTES);
    let multipart_pairs: Vec<_> = DATA_PLANE_MULTIPART_ROUTES
        .iter()
        .map(|m| (m.method, m.template))
        .collect();
    check_unique("DATA_PLANE_MULTIPART_ROUTES", &multipart_pairs);
    let query_pairs: Vec<_> = DATA_PLANE_QUERY_ROUTES
        .iter()
        .map(|q| (q.method, q.template))
        .collect();
    check_unique("DATA_PLANE_QUERY_ROUTES", &query_pairs);
    let admin_query_pairs: Vec<_> = DATA_PLANE_ADMIN_QUERY_ROUTES
        .iter()
        .map(|&(m, p, _)| (m, p))
        .collect();
    check_unique("DATA_PLANE_ADMIN_QUERY_ROUTES", &admin_query_pairs);
    let allowlist = check_unique(
        "DATA_PLANE_UNWALKED_ALLOWLIST",
        DATA_PLANE_UNWALKED_ALLOWLIST,
    );

    let input_routes: BTreeSet<_> = all_data_plane_input_routes()
        .into_iter()
        .map(|(m, p)| (m.to_string(), p.to_string()))
        .collect();
    let overlap: Vec<_> = input_routes.intersection(&allowlist).collect();
    assert!(
        overlap.is_empty(),
        "routes listed as both input and unwalked allowlist: {overlap:?}"
    );

    let registered = registered_data_plane_routes_for(&["get", "post", "put", "patch", "delete"]);
    let templated: BTreeSet<_> = registered
        .iter()
        .filter(|(_, path)| path.contains('{'))
        .cloned()
        .collect();
    assert_eq!(
        path_routes, templated,
        "DATA_PLANE_PATH_ROUTES must list exactly the registered routes with a path parameter"
    );
    let classified: BTreeSet<_> = input_routes.union(&allowlist).cloned().collect();
    let unclassified: Vec<_> = registered.difference(&classified).collect();
    assert!(
        unclassified.is_empty(),
        "unclassified data-plane routes in server.rs: {unclassified:?}"
    );
    let stale: Vec<_> = classified.difference(&registered).collect();
    assert!(
        stale.is_empty(),
        "stale classified data-plane routes: {stale:?}"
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

async fn small_payload_test_context() -> AppTestContext {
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
    AppTestContext::new_with_config(config, vec![]).await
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
    let ctx = small_payload_test_context().await;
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

async fn probe_400(
    app: &axum::Router,
    case: &str,
    request: Request<Body>,
    expected_code: &str,
    is_messages: bool,
    expects_header: bool,
) -> serde_json::Value {
    let (status, response_type, _, error_code, body) = send_raw_probe(app, request).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {body}");
    assert!(
        media_type(&response_type).is_some_and(|mt| mt.eq_ignore_ascii_case("application/json")),
        "{case}: expected application/json, got {response_type:?} ({body})"
    );
    if expects_header {
        assert_eq!(
            error_code.as_deref(),
            Some(expected_code),
            "{case}: expected {HEADER_X_SMG_ERROR_CODE}={expected_code}, got {error_code:?} ({body})"
        );
    }
    assert_eq!(
        body["error"]["type"], "invalid_request_error",
        "{case}: {body}"
    );
    assert!(body["error"]["message"].is_string(), "{case}: {body}");
    if is_messages {
        assert_eq!(body["type"], "error", "{case}: {body}");
        assert!(body["request_id"].is_string(), "{case}: {body}");
    } else {
        assert_eq!(body["error"]["code"], expected_code, "{case}: {body}");
    }
    body
}

#[expect(
    clippy::expect_used,
    reason = "test helper: static HTTP probe requests must build"
)]
async fn verify_shared_input_routes(
    app: &axum::Router,
    verified_routes: &mut BTreeSet<(&'static str, &'static str)>,
) {
    for &(method, template) in DATA_PLANE_JSON_ROUTES {
        let uri = concrete_path(template);
        let is_messages = is_messages_route(template);
        let plain_req = Request::builder()
            .method(method)
            .uri(&uri)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from("{bad"))
            .expect("plain probe request builds");
        let plain_case = format!("{method} {uri} (plain_malformed_json)");
        let plain_body = probe_400(
            app,
            &plain_case,
            plain_req,
            "invalid_json",
            is_messages,
            true,
        )
        .await;
        let gzip_req = Request::builder()
            .method(method)
            .uri(&uri)
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "gzip")
            .body(Body::from(Bytes::from_static(GZIP_MALFORMED_JSON)))
            .expect("gzip probe request builds");
        let gzip_case = format!("{method} {uri} (valid_gzip_malformed_json)");
        let gzip_body =
            probe_400(app, &gzip_case, gzip_req, "invalid_json", is_messages, true).await;
        assert_eq!(
            gzip_body["error"]["message"], plain_body["error"]["message"],
            "{gzip_case}: gzip error message diverged from uncompressed malformed JSON"
        );
        verified_routes.insert((method, template));
    }

    for &(method, template) in DATA_PLANE_PATH_ROUTES {
        let slots = path_slots(template);
        assert!(!slots.is_empty(), "path route has no slot: {template}");
        for slot in slots {
            let uri = path_with_bad_slot(template, slot);
            let mut b = Request::builder().method(method).uri(&uri);
            let req_body = if method == "POST" {
                b = b.header(CONTENT_TYPE, "text/plain");
                Body::from("{bad")
            } else {
                Body::empty()
            };
            let req = b.body(req_body).expect("path probe request builds");
            let case = format!("{method} {uri} (bad_path_slot={slot})");
            let body = probe_400(app, &case, req, "invalid_value", false, true).await;
            assert_eq!(body["error"]["param"], slot, "{case}: {body}");
        }
        verified_routes.insert((method, template));
    }

    for &(method, template, query) in DATA_PLANE_ADMIN_QUERY_ROUTES {
        let uri = format!("{}?{query}", concrete_path(template));
        let req = Request::builder()
            .method(method)
            .uri(&uri)
            .body(Body::empty())
            .expect("admin query probe request builds");
        let case = format!("{method} {uri} (bad_admin_query)");
        let (status, response_type, _, _, body) = send_raw_probe(app, req).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {body}");
        assert!(
            media_type(&response_type)
                .is_some_and(|mt| mt.eq_ignore_ascii_case("application/json")),
            "{case}: expected application/json, got {response_type:?} ({body})"
        );
        assert_eq!(body["code"], "BAD_REQUEST", "{case}: {body}");
        assert!(body["error"].is_string(), "{case}: {body}");
        verified_routes.insert((method, template));
    }

    for probe in DATA_PLANE_MULTIPART_ROUTES {
        let uri = match probe.query {
            Some(q) => format!("{}?{q}", concrete_path(probe.template)),
            None => concrete_path(probe.template),
        };
        let req = Request::builder()
            .method(probe.method)
            .uri(&uri)
            .header(CONTENT_TYPE, probe.content_type)
            .body(Body::from(probe.body))
            .expect("multipart probe request builds");
        let case = format!("{} {uri} (bad_multipart)", probe.method);
        probe_400(app, &case, req, "invalid_multipart", false, true).await;
        verified_routes.insert((probe.method, probe.template));
    }
}

/// Every mounted data-plane input route returns a JSON error envelope on
/// extractor failures across decoded-gzip JSON bodies, `ValidatedPath` slots,
/// query parsing, control-plane `AdminQuery`, and multipart uploads.
#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "prints the all-input-routes RESULT summary line when run with --nocapture"
)]
async fn every_data_plane_input_route_holds_json_error_envelope() {
    let ctx = small_payload_test_context().await;
    let app = ctx.create_app();
    let mut verified_routes = BTreeSet::new();

    verify_shared_input_routes(&app, &mut verified_routes).await;

    for probe in DATA_PLANE_QUERY_ROUTES {
        let uri = format!("{}?{}", concrete_path(probe.template), probe.query);
        let req = Request::builder()
            .method(probe.method)
            .uri(&uri)
            .body(Body::empty())
            .expect("query probe request builds");
        let case = format!("{} {uri} (bad_query)", probe.method);
        let body = probe_400(&app, &case, req, probe.code, false, probe.emits_header).await;
        if let Some(param) = probe.param {
            assert_eq!(body["error"]["param"], param, "{case}: {body}");
        }
        verified_routes.insert((probe.method, probe.template));
    }

    let expected_routes = all_data_plane_input_routes();
    assert_eq!(verified_routes, expected_routes);
    let verified = verified_routes.len();
    let total = expected_routes.len();
    let pct = verified * 100 / total;
    eprintln!("RESULT data_plane_all_input_routes_verified={verified}/{total} pct={pct}");

    ctx.shutdown().await;
}

struct StrictQueryProbe {
    method: &'static str,
    template: &'static str,
    query: Option<&'static str>,
    content_type: Option<&'static str>,
    expected_code: Option<&'static str>,
    label: &'static str,
}

const DATA_PLANE_STRICT_QUERY_PROBES: &[StrictQueryProbe] = &[
    StrictQueryProbe {
        method: "GET",
        template: "/v1/realtime",
        query: None,
        content_type: None,
        expected_code: None,
        label: "missing_required_model",
    },
    StrictQueryProbe {
        method: "GET",
        template: "/v1/realtime",
        query: Some("model="),
        content_type: None,
        expected_code: None,
        label: "empty_required_model",
    },
    StrictQueryProbe {
        method: "GET",
        template: "/v1/realtime",
        query: Some("model=%20"),
        content_type: None,
        expected_code: None,
        label: "blank_required_model",
    },
    StrictQueryProbe {
        method: "POST",
        template: "/v1/realtime/calls",
        query: None,
        content_type: Some("application/sdp"),
        expected_code: Some("missing_model"),
        label: "missing_required_model_sdp",
    },
    StrictQueryProbe {
        method: "POST",
        template: "/v1/realtime/calls",
        query: Some("model="),
        content_type: Some("application/sdp"),
        expected_code: Some("missing_model"),
        label: "empty_required_model_sdp",
    },
    StrictQueryProbe {
        method: "POST",
        template: "/v1/realtime/calls",
        query: Some("model=%20"),
        content_type: Some("application/sdp"),
        expected_code: Some("missing_model"),
        label: "blank_required_model_sdp",
    },
    StrictQueryProbe {
        method: "GET",
        template: "/v1/responses/{response_id}",
        query: Some("include[]=bogus"),
        content_type: None,
        expected_code: Some("invalid_value"),
        label: "include_query_header",
    },
    StrictQueryProbe {
        method: "GET",
        template: "/v1/responses/{response_id}/input_items",
        query: Some("include[]=bogus"),
        content_type: None,
        expected_code: Some("invalid_value"),
        label: "include_query_header",
    },
];

async fn strict_400_check(
    app: &axum::Router,
    case: &str,
    request: Request<Body>,
    expected_code: Option<&str>,
) -> Result<(), String> {
    let (status, response_type, _, error_code, body) = send_raw_probe(app, request).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "{case}: expected 400 Bad Request, body={body}"
    );
    if !media_type(&response_type).is_some_and(|mt| mt.eq_ignore_ascii_case("application/json")) {
        return Err(format!("content_type={response_type:?} body={body}"));
    }
    if body["error"]["type"] != "invalid_request_error"
        || !body["error"]["message"]
            .as_str()
            .is_some_and(|msg| !msg.is_empty())
    {
        return Err(format!("invalid_envelope body={body}"));
    }
    let Some(body_code) = body["error"]["code"]
        .as_str()
        .filter(|code| !code.is_empty())
    else {
        return Err(format!("missing_body_error_code body={body}"));
    };
    if let Some(exp) = expected_code {
        if body_code != exp {
            return Err(format!("body_code={body_code:?} expected={exp:?}"));
        }
    }
    if error_code.as_deref() != Some(body_code) {
        return Err(format!(
            "{HEADER_X_SMG_ERROR_CODE}={error_code:?} expected={body_code:?}"
        ));
    }
    Ok(())
}

/// Measures all 36 registered data-plane input routes against JSON error
/// envelope parity, unconditional `X-SMG-Error-Code` on every non-admin input
/// route (without `emits_header: false` exemptions; `GET /loads` keeps its
/// `AdminQuery` control-plane envelope), and required-query refusal parity.
#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "prints the strict parity RESULT summary line when run with --nocapture"
)]
async fn measure_strict_header_and_required_query_parity() {
    let ctx = small_payload_test_context().await;
    let app = ctx.create_app();
    let expected_routes = all_data_plane_input_routes();
    let mut verified_routes = BTreeSet::new();
    let mut strict_failed: BTreeMap<(&str, &str), Vec<String>> = BTreeMap::new();

    verify_shared_input_routes(&app, &mut verified_routes).await;

    for probe in DATA_PLANE_QUERY_ROUTES {
        let uri = format!("{}?{}", concrete_path(probe.template), probe.query);
        let req = Request::builder()
            .method(probe.method)
            .uri(&uri)
            .body(Body::empty())
            .expect("strict query probe builds");
        let case = format!("{} {uri} (strict_query)", probe.method);
        if let Err(reason) = strict_400_check(&app, &case, req, Some(probe.code)).await {
            assert!(
                !probe.emits_header,
                "strict header regression on {case}: {reason}"
            );
            strict_failed
                .entry((probe.method, probe.template))
                .or_default()
                .push(format!("query({}): {reason}", probe.query));
        }
        verified_routes.insert((probe.method, probe.template));
    }

    assert_eq!(verified_routes, expected_routes);

    for probe in DATA_PLANE_STRICT_QUERY_PROBES {
        assert!(
            expected_routes.contains(&(probe.method, probe.template)),
            "strict probe route not in input set: {} {}",
            probe.method,
            probe.template
        );
        let base = concrete_path(probe.template);
        let uri = match probe.query {
            Some(q) => format!("{base}?{q}"),
            None => base,
        };
        let mut req_builder = Request::builder().method(probe.method).uri(&uri);
        if let Some(ct) = probe.content_type {
            req_builder = req_builder.header(CONTENT_TYPE, ct);
        }
        let req = req_builder
            .body(Body::empty())
            .expect("strict extra probe builds");
        let case = format!("{} {uri} ({})", probe.method, probe.label);
        if let Err(reason) = strict_400_check(&app, &case, req, probe.expected_code).await {
            strict_failed
                .entry((probe.method, probe.template))
                .or_default()
                .push(format!("{}: {reason}", probe.label));
        }
    }

    let total = expected_routes.len();
    let passed = total - strict_failed.len();
    let pct = f64::from(u32::try_from(passed).expect("route count fits u32")) * 100.0
        / f64::from(u32::try_from(total).expect("route count fits u32"));
    for ((method, template), reasons) in &strict_failed {
        eprintln!("STRICT_GAP {method} {template}: {}", reasons.join("; "));
    }
    eprintln!("RESULT data_plane_strict_input_routes_verified={passed}/{total} pct={pct:.1}");

    ctx.shutdown().await;
}
