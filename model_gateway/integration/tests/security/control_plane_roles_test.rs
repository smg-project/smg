use axum::{
    body::Body,
    extract::Request,
    http::{
        header::{AUTHORIZATION, CONTENT_TYPE},
        StatusCode,
    },
    Router,
};
use smg::server::GATED_ROUTES;
use smg_auth::{ApiKeyEntry, ControlPlaneAuthConfig, ControlPlaneAuthState, Role};
use tower::ServiceExt;

use crate::common::{
    test_app::create_test_app_with_context_and_auth, AppTestContext, TestRouterConfig,
    TestWorkerConfig,
};

pub(super) const ADMIN_KEY: &str = "matrix-admin-key";
const USER_KEY: &str = "matrix-user-key";

const READ_ROUTES: &[(&str, &str)] = &[
    ("GET", "/inflight"),
    ("GET", "/workers"),
    ("GET", "/get_loads"),
    ("GET", "/policy/explain/no-such-request"),
    ("GET", "/v1/tokenizers"),
    ("GET", "/wasm"),
];

const WRITE_ROUTES: &[(&str, &str)] = &[
    ("POST", "/flush_cache"),
    ("POST", "/workers"),
    ("DELETE", "/workers/no-such-worker"),
    ("POST", "/v1/tokenizers"),
    ("POST", "/stop_profile"),
    ("POST", "/heap_profile"),
];

pub(super) fn control_plane_auth(audit_enabled: bool) -> ControlPlaneAuthState {
    ControlPlaneAuthState::new(
        ControlPlaneAuthConfig {
            jwt: None,
            api_keys: vec![
                ApiKeyEntry::new("admin", "Admin", ADMIN_KEY, Role::Admin),
                ApiKeyEntry::new("reader", "Reader", USER_KEY, Role::User),
            ],
            audit_enabled,
        },
        None,
    )
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper: a malformed request is a test bug"
)]
pub(super) async fn status(
    app: &Router,
    method: &str,
    path: &str,
    key: Option<&str>,
) -> StatusCode {
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json");
    if let Some(key) = key {
        request = request.header(AUTHORIZATION, format!("Bearer {key}"));
    }
    let body = if method == "GET" {
        Body::empty()
    } else {
        Body::from("{}")
    };
    app.clone()
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap()
        .status()
}

fn reached_the_handler(status: StatusCode) -> bool {
    status != StatusCode::UNAUTHORIZED && status != StatusCode::FORBIDDEN
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "the test owns both loopback servers and aborts them on completion"
)]
async fn control_plane_worker_drain_split_listener() {
    use std::time::Duration;

    use axum::http::header::CACHE_CONTROL;
    use serde_json::{json, Value};
    use tokio::{net::TcpListener, task::JoinHandle};

    async fn serve(app: Router) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (base, task)
    }

    const SERVING: &str = "drain-serving-key";
    let mut config = TestRouterConfig::round_robin(4359);
    config.api_key = Some(SERVING.into());
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(20359)]).await;
    let id = ctx
        .app_context
        .worker_registry
        .get_id_by_url(ctx.worker_url_for(20359))
        .unwrap();
    let apps = ctx.create_apps_with_auth(Some(control_plane_auth(false)), true);
    let (admin, admin_server) = serve(apps.admin.unwrap()).await;
    let (data, data_server) = serve(apps.data).await;
    let client = smg::server::http_client_builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();

    let served = client
        .post(format!("{data}/generate"))
        .bearer_auth(SERVING)
        .json(&json!({"text":"hi", "stream":false}))
        .send()
        .await
        .unwrap();
    assert_eq!(served.status(), StatusCode::OK);
    let delete = |key| {
        client
            .delete(format!("{admin}/workers/{}?report_drain=true", id.as_str()))
            .bearer_auth(key)
    };
    let forbidden = delete(USER_KEY).send().await.unwrap();
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    assert!(forbidden.headers()[CONTENT_TYPE]
        .to_str()
        .unwrap()
        .starts_with("text/plain"));
    let accepted = delete(ADMIN_KEY).send().await.unwrap();
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    let body: Value = accepted.json().await.unwrap();
    let receipt = &body["drain"];
    let path = receipt["status_url"].as_str().unwrap();
    let lookup = |path: &str| client.get(format!("{admin}{path}"));
    for key in [USER_KEY, ADMIN_KEY] {
        let response = lookup(path).bearer_auth(key).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CACHE_CONTROL], "no-store");
        let mut status: Value = response.json().await.unwrap();
        let state = status.as_object_mut().unwrap().remove("state").unwrap();
        assert!(matches!(
            state.as_str(),
            Some("pending" | "stopped" | "drained")
        ));
        assert_eq!(&status, receipt);
    }
    for request in [lookup(path), lookup(path).bearer_auth(SERVING)] {
        let denied = request.send().await.unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(denied.headers()[CACHE_CONTROL], "no-store");
        assert!(denied.headers()[CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/plain"));
    }
    let hidden = client
        .get(format!("{data}{path}"))
        .bearer_auth(ADMIN_KEY)
        .send()
        .await
        .unwrap();
    assert_eq!(hidden.status(), StatusCode::NOT_FOUND);
    let gateway = receipt["gateway_instance_id"].as_str().unwrap();
    let token = receipt["receipt_id"].as_str().unwrap();
    for (path, status, code) in [
        (
            path.replace(gateway, "bad"),
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
        ),
        (
            path.replace(token, "bad"),
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
        ),
        (
            path.replace(token, "00000000-0000-0000-0000-000000000000"),
            StatusCode::NOT_FOUND,
            "WORKER_DRAIN_NOT_FOUND",
        ),
    ] {
        let response = lookup(&path).bearer_auth(USER_KEY).send().await.unwrap();
        assert_eq!(response.status(), status);
        assert_eq!(response.headers()[CACHE_CONTROL], "no-store");
        assert_eq!(response.json::<Value>().await.unwrap()["code"], code);
    }
    admin_server.abort();
    data_server.abort();
    ctx.shutdown().await;
}

#[tokio::test]
async fn control_plane_role_matrix() {
    let config = TestRouterConfig::round_robin(4350);
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(20350)]).await;
    let app = create_test_app_with_context_and_auth(
        ctx.router.clone(),
        ctx.app_context.clone(),
        Some(control_plane_auth(false)),
    );

    for (method, path) in READ_ROUTES.iter().chain(WRITE_ROUTES) {
        assert_eq!(
            status(&app, method, path, None).await,
            StatusCode::UNAUTHORIZED,
            "{method} {path} without a key"
        );
        assert_eq!(
            status(&app, method, path, Some("not-a-configured-key")).await,
            StatusCode::UNAUTHORIZED,
            "{method} {path} with an unknown key"
        );
        let admin = status(&app, method, path, Some(ADMIN_KEY)).await;
        assert!(
            reached_the_handler(admin),
            "{method} {path} with the admin key: {admin}"
        );
    }

    for (method, path) in READ_ROUTES {
        let user = status(&app, method, path, Some(USER_KEY)).await;
        assert!(
            reached_the_handler(user),
            "{method} {path} with the user key: {user}"
        );
    }
    for (method, path) in WRITE_ROUTES {
        assert_eq!(
            status(&app, method, path, Some(USER_KEY)).await,
            StatusCode::FORBIDDEN,
            "{method} {path} with the user key"
        );
    }

    assert!(!GATED_ROUTES.is_empty(), "the gated group has a member");
    for (method, path) in GATED_ROUTES {
        assert_eq!(
            status(&app, method, path, None).await,
            StatusCode::UNAUTHORIZED,
            "{method} {path} without a key"
        );
        assert_eq!(
            status(&app, method, path, Some("not-a-configured-key")).await,
            StatusCode::UNAUTHORIZED,
            "{method} {path} with an unknown key"
        );
        assert_eq!(
            status(&app, method, path, Some(USER_KEY)).await,
            StatusCode::FORBIDDEN,
            "{method} {path} with the user key"
        );
        let admin = status(&app, method, path, Some(ADMIN_KEY)).await;
        assert!(
            !matches!(
                admin,
                StatusCode::UNAUTHORIZED
                    | StatusCode::FORBIDDEN
                    | StatusCode::NOT_FOUND
                    | StatusCode::METHOD_NOT_ALLOWED
            ),
            "{method} {path} with the admin key passes the gate: {admin}"
        );
    }

    ctx.shutdown().await;
}
