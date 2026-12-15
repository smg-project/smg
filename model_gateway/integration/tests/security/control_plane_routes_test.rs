//! The API document's source lists must match the control-plane methods and paths.
//! Check RL separately. The gateway mounts `/v1/rl` under the same control-plane
//! authentication only with RL enabled.

use std::collections::BTreeSet;

use axum::http::StatusCode;
use openapi_gen::{CONTROL_PLANE_ROUTES, RL_CONTROL_PLANE_ROUTES};
use smg::server::GATED_ROUTES;

use super::control_plane_roles_test::{control_plane_auth, status, ADMIN_KEY};
use crate::common::{
    test_app::create_test_app_with_context_and_auth, AppTestContext, TestRouterConfig,
    TestWorkerConfig,
};

fn concrete(path: &str) -> String {
    path.replace("{worker_id}", "no-such-worker")
        .replace("{module_uuid}", "no-such-module")
        .replace("{tokenizer_id}", "no-such-tokenizer")
}

#[tokio::test]
async fn every_listed_route_sits_behind_the_control_plane_authentication_and_answers_its_method() {
    let config = TestRouterConfig::round_robin(4354);
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(20354)]).await;
    let app = create_test_app_with_context_and_auth(
        ctx.router.clone(),
        ctx.app_context.clone(),
        Some(control_plane_auth()),
    );

    for (method, path) in CONTROL_PLANE_ROUTES {
        let path = concrete(path);
        // An unknown path hits the 404 fallback outside authentication.
        assert_eq!(
            status(&app, method, &path, None).await,
            StatusCode::UNAUTHORIZED,
            "{method} {path} is not behind the control-plane authentication"
        );
        assert_ne!(
            status(&app, method, &path, Some(ADMIN_KEY)).await,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {path} is listed and not registered"
        );
    }

    ctx.shutdown().await;
}

const SERVER_SOURCE: &str = include_str!("../../../src/server.rs");

const RL_SOURCE: &str = include_str!("../../../../crates/rl/src/lib.rs");

/// Include the start marker and exclude the end marker.
#[expect(
    clippy::panic,
    reason = "test helper: a missing marker in a source is a test bug, named in the panic"
)]
fn between(source: &'static str, start_marker: &str, end_marker: &str) -> &'static str {
    let start = source
        .find(start_marker)
        .unwrap_or_else(|| panic!("the source has no {start_marker:?}"));
    let end = source[start..]
        .find(end_marker)
        .unwrap_or_else(|| panic!("the source has no {end_marker:?} after {start_marker:?}"));
    &source[start..start + end]
}

fn source_between(start_marker: &str, end_marker: &str) -> &'static str {
    between(SERVER_SOURCE, start_marker, end_marker)
}

/// Ignore commented-out routes while preserving `//` in quoted paths.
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
    reason = "test helper: a route call without a path is a test bug"
)]
fn routes_in(region: &str) -> BTreeSet<(String, String)> {
    let mut routes = BTreeSet::new();
    let region = without_line_comments(region);
    for call in region.split(".route(").skip(1) {
        let path = call.split('"').nth(1).expect("a route call names its path");
        for method in ["get", "post", "put", "patch", "delete"] {
            let builder = &call[call.find('"').map_or(0, |at| at + path.len() + 2)..];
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

fn registered_routes() -> BTreeSet<(String, String)> {
    routes_in(source_between(
        "let admin_routes = Router::new()",
        "let apply_control_plane_auth",
    ))
}

fn gated_group_routes() -> BTreeSet<(String, String)> {
    routes_in(source_between("fn gated_control_plane_routes()", "\n}\n"))
}

/// Map the RL handlers' parameter names to the ones clients see in the API document.
const RL_PARAMETER_NAMES: &[(&str, &str)] = &[("{id}", "{worker_id}"), ("{*path}", "{path}")];

fn rl_router_routes() -> BTreeSet<(String, String)> {
    routes_in(between(RL_SOURCE, "pub fn router<", "\n}\n"))
        .into_iter()
        .map(|(method, path)| {
            let path = RL_PARAMETER_NAMES
                .iter()
                .fold(path, |path, (router, document)| {
                    path.replace(router, document)
                });
            (method, format!("/v1/rl{path}"))
        })
        .collect()
}

#[test]
fn a_route_call_in_a_comment_is_not_a_registered_route() {
    let region = r#"
        Router::new()
            // .route("/retired", get(handler))
            .route("/live", get(handler)) // once .route("/noted", post(handler))
            .route("/paths//doubled", delete(handler))
            .route("/quoted", post(handler))
    "#;
    let registered = |method: &str, path: &str| (method.to_string(), path.to_string());

    assert_eq!(
        routes_in(region),
        BTreeSet::from([
            registered("DELETE", "/paths//doubled"),
            registered("GET", "/live"),
            registered("POST", "/quoted"),
        ])
    );
}

#[test]
fn every_route_the_rl_router_registers_is_listed() {
    let listed: BTreeSet<(String, String)> = RL_CONTROL_PLANE_ROUTES
        .iter()
        .map(|(method, path)| (method.to_string(), path.to_string()))
        .collect();
    assert_eq!(
        rl_router_routes(),
        listed,
        "the RL router's routes and RL_CONTROL_PLANE_ROUTES differ"
    );
}

#[test]
fn every_route_the_gated_group_registers_is_listed() {
    let listed: BTreeSet<(String, String)> = GATED_ROUTES
        .iter()
        .map(|(method, path)| (method.to_string(), path.to_string()))
        .collect();
    assert_eq!(
        gated_group_routes(),
        listed,
        "the gated group's routes and GATED_ROUTES differ"
    );
}

#[test]
fn every_route_the_table_registers_is_listed() {
    // The gated group lies outside `registered_routes`. Its separate equality test lets
    // `GATED_ROUTES` stand in for it here.
    let mut registered = registered_routes();
    registered.extend(
        GATED_ROUTES
            .iter()
            .map(|(method, path)| (method.to_string(), path.to_string())),
    );
    let listed: BTreeSet<(String, String)> = CONTROL_PLANE_ROUTES
        .iter()
        .map(|(method, path)| (method.to_string(), path.to_string()))
        .collect();

    assert!(
        registered.len() >= 20,
        "the route groups were read: {registered:?}"
    );
    let unlisted: Vec<_> = registered.difference(&listed).collect();
    assert!(
        unlisted.is_empty(),
        "registered on the control plane and missing from the API document's list: {unlisted:?}"
    );
    let unregistered: Vec<_> = listed.difference(&registered).collect();
    assert!(
        unregistered.is_empty(),
        "listed for the API document and not registered: {unregistered:?}"
    );
}
