use axum::{
    body::Body,
    extract::Request,
    http::{
        header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_TYPE},
        StatusCode,
    },
    response::Response,
    Router,
};
use serde_json::{json, Value};
use smg_auth::AuditResource;
use tower::ServiceExt;

use super::control_plane_roles_test::{control_plane_auth, ADMIN_KEY};
use crate::common::{AppTestContext, TestRouterConfig, TestWorkerConfig};

#[expect(
    clippy::unwrap_used,
    reason = "test helper: a malformed request is a test bug"
)]
async fn call(
    app: &Router,
    method: &str,
    path: &str,
    body: Option<Value>,
    key: Option<&str>,
) -> Response {
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header(CONTENT_TYPE, "application/json");
    if let Some(key) = key {
        request = request.header(AUTHORIZATION, format!("Bearer {key}"));
    }
    let body = match body {
        Some(body) => Body::from(body.to_string()),
        None => Body::empty(),
    };
    app.clone()
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap()
}

#[expect(clippy::unwrap_used, reason = "test helper: the answer is JSON")]
async fn json_body(response: Response) -> Value {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn a_worker_replacement_names_its_worker_id_and_a_refusal_or_a_read_names_none() {
    let config = TestRouterConfig::round_robin(4351);
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(20351)]).await;
    let app = ctx.create_app();

    let listed = call(&app, "GET", "/workers", None, None).await;
    assert_eq!(listed.status(), StatusCode::OK);
    assert!(
        listed.extensions().get::<AuditResource>().is_none(),
        "a read names no resource"
    );
    let worker = json_body(listed).await["workers"][0].clone();
    let (worker_id, url) = (
        worker["id"].as_str().unwrap(),
        worker["url"].as_str().unwrap(),
    );

    let replaced = call(
        &app,
        "PUT",
        &format!("/workers/{worker_id}"),
        Some(json!({ "url": url, "priority": 7 })),
        None,
    )
    .await;
    assert_eq!(replaced.status(), StatusCode::ACCEPTED);
    assert_eq!(
        replaced.extensions().get::<AuditResource>(),
        Some(&AuditResource(worker_id.to_string())),
        "the accepted replacement names the worker it queued"
    );

    let refused = call(&app, "POST", "/workers", Some(json!({})), None).await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    assert!(
        refused.extensions().get::<AuditResource>().is_none(),
        "a refused body names no resource"
    );

    ctx.shutdown().await;
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "the fixture registers a worker and the accepted DELETE returns a receipt"
)]
async fn control_plane_worker_drain_names_only_the_accepted_mutation() {
    let mut config = TestRouterConfig::round_robin(4360);
    config.api_key = Some("serving-key".into());
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(20360)]).await;
    let id = ctx
        .app_context
        .worker_registry
        .get_id_by_url(ctx.worker_url_for(20360))
        .unwrap();
    let admin = ctx
        .create_apps_with_auth(Some(control_plane_auth(true)), true)
        .admin
        .unwrap();
    let worker = format!("/workers/{}", id.as_str());
    let delete = format!("{worker}?report_drain=true");

    let refused = call(
        &admin,
        "DELETE",
        &format!("{worker}?report_drain=invalid"),
        None,
        Some(ADMIN_KEY),
    )
    .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    assert!(refused.extensions().get::<AuditResource>().is_none());

    let accepted = call(&admin, "DELETE", &delete, None, Some(ADMIN_KEY)).await;
    assert_eq!(accepted.status(), StatusCode::ACCEPTED);
    assert_eq!(
        accepted.extensions().get::<AuditResource>(),
        Some(&AuditResource(id.as_str().to_owned()))
    );
    let body = json_body(accepted).await;
    let path = body["drain"]["status_url"].as_str().unwrap();
    let read = call(&admin, "GET", path, None, Some(ADMIN_KEY)).await;
    assert_eq!(read.status(), StatusCode::OK);
    assert!(read.extensions().get::<AuditResource>().is_none());

    let fallback = ctx.create_app();
    for (method, uri) in [("DELETE", delete.as_str()), ("GET", path)] {
        let oversized = Request::builder()
            .method(method)
            .uri(uri)
            .header(CONTENT_LENGTH, ctx.config.max_payload_size + 1)
            .body(Body::empty())
            .unwrap();
        let rejected = admin.clone().oneshot(oversized).await.unwrap();
        assert_eq!(rejected.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            json_body(rejected).await["error"]["code"],
            "request_body_too_large"
        );
        let denied = call(&fallback, method, uri, None, None).await;
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
        assert!(denied.extensions().get::<AuditResource>().is_none());
        assert_eq!(json_body(denied).await["error"]["code"], "invalid_api_key");
    }
    ctx.shutdown().await;
}

#[tokio::test]
#[expect(
    clippy::unwrap_used,
    reason = "the in-process gateway must admit the audited removal"
)]
async fn control_plane_shutdown_can_answer_503_while_an_audited_removal_still_runs() {
    use std::{sync::Arc, time::Duration};

    use openai_protocol::worker::HealthCheckConfig;
    use smg_worker::{
        registry::event::WorkerEvent,
        test_support::{no_health_check, BasicWorkerBuilder},
    };

    let ctx = AppTestContext::new_with_config(TestRouterConfig::round_robin(4361), vec![]).await;
    let registry = &ctx.app_context.worker_registry;
    let worker = BasicWorkerBuilder::new("http://audit:8000")
        .health_config(HealthCheckConfig {
            drain_settle_secs: 0,
            ..no_health_check()
        })
        .build();
    let id = registry.register(Arc::new(worker)).unwrap();
    let admin = ctx
        .create_apps_with_auth(Some(control_plane_auth(true)), true)
        .admin
        .unwrap();
    let mut events = registry.subscribe_events();
    let uri = format!("/workers/{}?report_drain=true", id.as_str());

    // On this current-thread runtime the audited mutation is spawned, not
    // polled inline. The shutdown notice can end the caller's wait first.
    ctx.app_context.inflight_tracker.give_up_drain();
    let response = call(&admin, "DELETE", &uri, None, Some(ADMIN_KEY)).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        json_body(response).await["error"]["code"],
        "server_shutting_down"
    );
    tokio::time::timeout(Duration::from_secs(10), async {
        while !matches!(events.recv().await.unwrap(), WorkerEvent::Removed { worker_id, .. } if worker_id == id) {}
    }).await.unwrap();
    ctx.shutdown().await;
}
