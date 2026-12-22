use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use openai_protocol::worker::{ConnectionMode, RuntimeType};
use serde_json::json;
use tower::ServiceExt;

use super::*;
use crate::{
    calls::{CallFailure, RankReply, RankedOutcome},
    config::RlConfig,
    router,
    testing::{test_client, worker, zmq_worker, FakeCalls, FakeEngine, FakeView},
};

fn state(workers: Vec<RlWorkerInfo>, timeout_secs: u64) -> Arc<RlState> {
    let cfg = RlConfig {
        enabled: true,
        control_timeout_secs: timeout_secs,
        fanout_concurrency: 4,
    };
    Arc::new(RlState::new(Arc::new(FakeView(workers)), cfg))
}

async fn json_body(resp: Response) -> Value {
    serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

#[tokio::test]
async fn forwards_method_path_query_body_and_worker_key_only() {
    let engine = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let mut w = worker("w1", &engine.url, RuntimeType::Vllm);
    w.api_key = Some("engine-secret".to_string());
    let app = router::<()>(state(vec![w], 5));

    let req = Request::post("/workers/w1/engine/pause?mode=keep&selector=engine%3Dvllm")
        .header("content-type", "application/json")
        .header("authorization", "Bearer caller-token")
        .header("x-request-id", "req-1")
        .header("x-smg-routing-key", "leak")
        .body(Body::from(r#"{"raw": "bytes"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["worker_id"], "w1");
    assert_eq!(body["status"], 200);
    assert_eq!(body["body"]["success"], true);
    assert!(body["latency_ms"].is_u64());

    let seen = engine.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].method, Method::POST);
    assert_eq!(seen[0].path, "/pause");
    assert_eq!(seen[0].query.as_deref(), Some("mode=keep"));
    assert_eq!(&seen[0].body[..], br#"{"raw": "bytes"}"#);
    assert_eq!(seen[0].headers["authorization"], "Bearer engine-secret");
    assert_eq!(seen[0].headers["x-request-id"], "req-1");
    assert!(seen[0].headers.get("x-smg-routing-key").is_none());
}

#[tokio::test]
async fn defaults_content_type_when_body_has_no_header() {
    let engine = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let app = router::<()>(state(
        vec![worker("w1", &engine.url, RuntimeType::Sglang)],
        5,
    ));

    let req = Request::post("/workers/w1/engine/update_weight_version")
        .header(
            "traceparent",
            "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
        )
        .body(Body::from(r#"{"new_version":"3"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let seen = engine.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].headers["content-type"], "application/json");
    assert_eq!(
        seen[0].headers["traceparent"],
        "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    );
    assert_eq!(&seen[0].body[..], br#"{"new_version":"3"}"#);
}

#[tokio::test]
async fn get_is_forwarded_and_text_bodies_are_wrapped() {
    let engine = FakeEngine::start(StatusCode::OK, json!("plain"), 0).await;
    let app = router::<()>(state(
        vec![worker("w1", &engine.url, RuntimeType::Sglang)],
        5,
    ));
    let resp = app
        .oneshot(
            Request::get("/workers/w1/engine/server_info")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(json_body(resp).await["body"], "plain");
    assert_eq!(engine.seen()[0].method, Method::GET);
}

#[tokio::test]
async fn upstream_status_is_mirrored_not_translated() {
    let engine = FakeEngine::start(
        StatusCode::INTERNAL_SERVER_ERROR,
        json!({"error": "boom"}),
        0,
    )
    .await;
    let app = router::<()>(state(
        vec![worker("w1", &engine.url, RuntimeType::Sglang)],
        5,
    ));
    let resp = app
        .oneshot(
            Request::post("/workers/w1/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = json_body(resp).await;
    assert_eq!(body["status"], 500);
    assert_eq!(body["body"]["error"], "boom");
}

#[tokio::test]
async fn errors_404_422_400_405() {
    let engine = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let mut grpc = worker("g1", &engine.url, RuntimeType::Sglang);
    grpc.connection_mode = ConnectionMode::Grpc;
    grpc.control_url = None;
    let app = router::<()>(state(
        vec![worker("w1", &engine.url, RuntimeType::Sglang), grpc],
        5,
    ));

    let r = app
        .clone()
        .oneshot(
            Request::post("/workers/zz/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::NOT_FOUND);
    assert_eq!(json_body(r).await["error"], "worker_not_found");

    let r = app
        .clone()
        .oneshot(
            Request::post("/workers/g1/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json_body(r).await["error"], "no_control_endpoint");

    let r = app
        .clone()
        .oneshot(
            Request::post("/workers/w1/engine/a/b/c/d/e")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(r).await["error"], "invalid_engine_path");

    let r = app
        .oneshot(
            Request::delete("/workers/w1/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert!(engine.seen().is_empty());
}

#[tokio::test]
async fn a_keyed_grpc_worker_refuses_a_plain_control_url_or_dial_override() {
    let control = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    for override_url in [false, true] {
        let mut w = worker("g1", "grpc://engine:30000", RuntimeType::TokenSpeed);
        w.connection_mode = ConnectionMode::Grpc;
        w.api_key = Some("ts-secret".to_string());
        if override_url {
            w.control_url = Some("https://engine:40100".to_string());
            w.control_dial_url = Some(control.url.clone());
        } else {
            w.control_url = Some(control.url.clone());
        }
        let app = router::<()>(state(vec![w], 5));
        let resp = app
            .oneshot(
                Request::post("/workers/g1/engine/pause_generation")
                    .body(Body::empty())
                    .expect("control request"),
            )
            .await
            .expect("control response");
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = json_body(resp).await;
        assert_eq!(body["error"], "no_control_endpoint");
        assert!(!body.to_string().contains("ts-secret"));
        assert!(control.seen().is_empty());
    }
}

#[tokio::test]
async fn an_unkeyed_grpc_worker_can_use_its_http_control_endpoint() {
    let control_app = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let mut w = worker("g1", "grpc://engine:30000", RuntimeType::TokenSpeed);
    w.connection_mode = ConnectionMode::Grpc;
    w.control_url = Some(control_app.url.clone());
    let app = router::<()>(state(vec![w], 5));

    let resp = app
        .oneshot(
            Request::post("/workers/g1/engine/pause_generation")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"mode":"wait"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = control_app.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].path, "/pause_generation");
    assert_eq!(&seen[0].body[..], br#"{"mode":"wait"}"#);
    assert!(!seen[0].headers.contains_key("authorization"));
}

#[tokio::test]
async fn control_url_without_a_client_is_reported_not_routed() {
    let mut w = worker("g2", "grpc://engine:30000", RuntimeType::TokenSpeed);
    w.connection_mode = ConnectionMode::Grpc;
    w.control_url = Some("http://ctl:1".to_string());
    w.control_client = Err("bad CA bundle".to_string());
    let app = router::<()>(state(vec![w], 5));
    let r = app
        .oneshot(
            Request::post("/workers/g2/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = json_body(r).await;
    assert_eq!(body["error"], "no_control_endpoint");
    let message = body["message"].as_str().unwrap();
    assert!(message.contains("bad CA bundle"), "{message}");
}

#[tokio::test]
async fn control_timeout_is_applied_per_request_on_the_worker_client() {
    let slow_engine = FakeEngine::start(StatusCode::OK, json!({}), 1500).await;
    let mut w = worker("slow", &slow_engine.url, RuntimeType::Sglang);
    w.control_client = Ok(test_client());
    let app = router::<()>(state(vec![w], 1));

    let r = app
        .oneshot(
            Request::post("/workers/slow/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::GATEWAY_TIMEOUT);
    let body = json_body(r).await;
    assert_eq!(body["error"], "upstream_timeout");
    assert!(body["message"]
        .as_str()
        .unwrap()
        .ends_with("timed out after 1s"));
}

#[tokio::test]
async fn unreachable_and_timeout_map_to_502_and_504() {
    let dead = worker("d1", "http://127.0.0.1:9", RuntimeType::Sglang);
    let slow_engine = FakeEngine::start(StatusCode::OK, json!({}), 1500).await;
    let slow = worker("s1", &slow_engine.url, RuntimeType::Sglang);
    let app = router::<()>(state(vec![dead, slow], 1));

    let r = app
        .clone()
        .oneshot(
            Request::post("/workers/d1/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(json_body(r).await["error"], "upstream_unreachable");

    let r = app
        .oneshot(
            Request::post("/workers/s1/engine/pause")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(json_body(r).await["error"], "upstream_timeout");
}

#[test]
fn large_text_bodies_are_truncated() {
    let big = vec![b'x'; BODY_CAP + 10];
    let (v, truncated) = parse_body(None, &big, false);
    assert!(truncated);
    assert_eq!(v.as_str().unwrap().len(), BODY_CAP);
}

#[tokio::test]
async fn large_json_bodies_are_truncated_and_flagged() {
    let engine = FakeEngine::start(
        StatusCode::OK,
        json!({"blob": "x".repeat(BODY_CAP + 4096)}),
        0,
    )
    .await;
    let app = router::<()>(state(
        vec![worker("w1", &engine.url, RuntimeType::Sglang)],
        5,
    ));
    let resp = app
        .oneshot(
            Request::get("/workers/w1/engine/server_info")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["body_truncated"], true);
    assert!(body["body"].as_str().unwrap().len() <= BODY_CAP);
}

#[tokio::test]
async fn a_worker_without_a_control_app_is_driven_over_its_engine_connection() {
    let calls = FakeCalls::succeeding(2);
    let app = router::<()>(state(vec![zmq_worker("z1", calls.clone())], 7));
    let resp = app
        .oneshot(
            Request::post("/workers/z1/engine/update_weights_from_disk")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model_path":"/ckpt","flush_cache":true}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["status"], 200);
    assert_eq!(body["body"], json!({"success": true, "message": ""}));
    let seen = calls.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].0, "update_weights_from_disk");
    assert_eq!(
        seen[0].1,
        Some(json!({"model_path": "/ckpt", "flush_cache": true}))
    );
    assert_eq!(seen[0].2, Duration::from_secs(7));

    let refused = FakeCalls::answering(Ok(vec![RankReply {
        success: false,
        message: "a pause is already in progress".to_string(),
    }]));
    let app = router::<()>(state(vec![zmq_worker("z2", refused.clone())], 7));
    let resp = app
        .oneshot(
            Request::post("/workers/z2/engine/pause_generation")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body = json_body(resp).await;
    assert_eq!(body["body"]["message"], "a pause is already in progress");
    assert_eq!(refused.seen()[0].1, None);

    let flushed = FakeCalls::succeeding(1);
    let app = router::<()>(state(vec![zmq_worker("z4", flushed.clone())], 7));
    let resp = app
        .oneshot(
            Request::post("/workers/z4/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        flushed.seen()[0],
        ("flush_cache".to_string(), None, Duration::from_secs(7))
    );
}

#[tokio::test]
async fn what_the_engine_connection_cannot_carry_is_refused() {
    let calls = FakeCalls::succeeding(1);
    let app = router::<()>(state(vec![zmq_worker("z1", calls.clone())], 5));
    for (request, status, code) in [
        (
            Request::get("/workers/z1/engine/get_weight_version")
                .body(Body::empty())
                .unwrap(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "no_control_endpoint",
        ),
        (
            Request::post("/workers/z1/engine/v1/loads")
                .body(Body::empty())
                .unwrap(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "no_control_endpoint",
        ),
        (
            Request::post("/workers/z1/engine/pause_generation")
                .body(Body::from("[1, 2]"))
                .unwrap(),
            StatusCode::BAD_REQUEST,
            "invalid_body",
        ),
    ] {
        let resp = app.clone().oneshot(request).await.unwrap();
        assert_eq!(resp.status(), status);
        assert_eq!(json_body(resp).await["error"], code);
    }
    assert!(calls.seen().is_empty());

    for (failure, status) in [
        (CallFailure::Timeout, StatusCode::GATEWAY_TIMEOUT),
        (
            CallFailure::Failed("engine not connected".to_string()),
            StatusCode::BAD_GATEWAY,
        ),
        (
            CallFailure::Unsupported(
                "the engine's handshake declares no control reply".to_string(),
            ),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        let app = router::<()>(state(
            vec![zmq_worker("z3", FakeCalls::answering(Err(failure)))],
            5,
        ));
        let resp = app
            .oneshot(
                Request::post("/workers/z3/engine/continue_generation")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), status);
    }
}

#[tokio::test]
async fn a_labelled_control_app_wins_over_the_engine_connection() {
    let control_app = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let calls = FakeCalls::succeeding(1);
    let mut w = zmq_worker("z1", calls.clone());
    w.control_url = Some(control_app.url.clone());
    let app = router::<()>(state(vec![w], 5));
    let resp = app
        .oneshot(
            Request::post("/workers/z1/engine/continue_generation")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(control_app.seen().len(), 1);
    assert!(calls.seen().is_empty());
}

#[tokio::test]
async fn control_dial_url_overrides_proxy_target_without_changing_discovery_control_url() {
    let dial_target = FakeEngine::start(StatusCode::OK, json!({"ok": true}), 0).await;
    let mut w = worker("w-sni", "https://10.0.0.9:8443", RuntimeType::Sglang);
    w.control_url = Some("https://10.0.0.9:8443".to_string());
    w.control_dial_url = Some(dial_target.url.clone());
    let app = router::<()>(state(vec![w], 5));

    let listing = app
        .clone()
        .oneshot(Request::get("/workers").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(listing.status(), StatusCode::OK);
    let listing_body = json_body(listing).await;
    assert_eq!(
        listing_body["workers"][0]["control_url"],
        "https://10.0.0.9:8443"
    );

    let resp = app
        .oneshot(
            Request::post("/workers/w-sni/engine/pause_generation")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = dial_target.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].path, "/pause_generation");
}

fn state_with_cache_clear(
    workers: Vec<RlWorkerInfo>,
    timeout_secs: u64,
    hook: Arc<crate::testing::FakeCacheClear>,
) -> Arc<RlState> {
    let cfg = RlConfig {
        enabled: true,
        control_timeout_secs: timeout_secs,
        fanout_concurrency: 4,
    };
    Arc::new(RlState::new(Arc::new(FakeView(workers)), cfg).with_cache_clear(hook))
}

#[tokio::test]
async fn single_worker_flush_cache_clears_cache_only_on_successful_flush() {
    use crate::testing::FakeCacheClear;

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let fail = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({"e": 1}), 0).await;
    let soft_fail = FakeEngine::start(
        StatusCode::OK,
        json!({"success": false, "message": "busy"}),
        0,
    )
    .await;
    let mixed_case_soft_fail = {
        use axum::{http::header::CONTENT_TYPE, routing::any, Router};
        use tokio::net::TcpListener;

        #[expect(clippy::disallowed_methods, reason = "test server task")]
        async fn start_mixed_case() -> String {
            let app = Router::new().route(
                "/{*path}",
                any(|| async {
                    (
                        StatusCode::OK,
                        [(CONTENT_TYPE, "Application/JSON")],
                        r#"{"success":false,"message":"busy"}"#,
                    )
                }),
            );
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://{addr}")
        }
        start_mixed_case().await
    };
    let slow = FakeEngine::start(StatusCode::OK, json!({}), 1500).await;

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(
        vec![
            worker("w_ok", &ok.url, RuntimeType::Sglang),
            worker("w_fail", &fail.url, RuntimeType::Sglang),
            worker("w_soft", &soft_fail.url, RuntimeType::Sglang),
            worker("w_soft_case", &mixed_case_soft_fail, RuntimeType::Sglang),
            worker("w_dead", "http://127.0.0.1:9", RuntimeType::Sglang),
            worker("w_slow", &slow.url, RuntimeType::Sglang),
        ],
        1,
        Arc::clone(&hook),
    ));

    let resp = app
        .clone()
        .oneshot(
            Request::post("/workers/w_ok/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(hook.take_flattened(), vec![ok.url.clone()]);

    let resp = app
        .clone()
        .oneshot(
            Request::get("/workers/w_ok/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(hook.take_flattened(), vec![ok.url.clone()]);

    for (wid, expected) in [
        ("w_fail", StatusCode::INTERNAL_SERVER_ERROR),
        ("w_soft", StatusCode::OK),
        ("w_soft_case", StatusCode::OK),
        ("w_dead", StatusCode::BAD_GATEWAY),
        ("w_slow", StatusCode::GATEWAY_TIMEOUT),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(format!("/workers/{wid}/engine/flush_cache"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), expected, "{wid}");
        assert!(
            hook.take_flattened().is_empty(),
            "{wid} must not trigger cache clear"
        );
    }
}

#[tokio::test]
async fn update_weights_clears_cache_according_to_flush_cache_payload() {
    use crate::testing::FakeCacheClear;

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(
        vec![worker("w1", &ok.url, RuntimeType::Sglang)],
        5,
        Arc::clone(&hook),
    ));

    for (method, path, body, should_clear, label) in [
        (
            Method::POST,
            "update_weights_from_disk",
            r#"{"model_path":"/ckpt","flush_cache":true}"#,
            true,
            "disk flush_cache=true",
        ),
        (
            Method::POST,
            "update_weights_from_distributed",
            r#"{"names":["w"],"flush_cache":true}"#,
            true,
            "distributed flush_cache=true",
        ),
        (
            Method::POST,
            "update_weights_from_tensor",
            r#"{"serialized_named_tensors":"x","flush_cache":true}"#,
            true,
            "tensor flush_cache=true",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            r#"{"model_path":"/ckpt","weight_version":"42"}"#,
            true,
            "disk flush_cache omitted defaults true",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            r#"{"model_path":"/ckpt","flush_cache":false}"#,
            false,
            "disk flush_cache=false",
        ),
        (
            Method::POST,
            "update_weights_from_distributed",
            r#"{"names":["w"],"flush_cache":false}"#,
            false,
            "distributed flush_cache=false",
        ),
        (
            Method::POST,
            "update_weights_from_mooncake",
            r#"{"version":7,"flush_cache":false}"#,
            false,
            "mooncake flush_cache=false",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            r#"{"model_path":"/ckpt","flush_cache":null}"#,
            false,
            "disk flush_cache=null",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            r#"{"model_path":"/ckpt","flush_cache":"true"}"#,
            false,
            "disk non-bool flush_cache",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            "",
            true,
            "disk empty body uses default flush_cache=true",
        ),
        (
            Method::POST,
            "update_weights_from_disk",
            "{not json",
            false,
            "disk malformed json body",
        ),
        (
            Method::GET,
            "update_weights_from_disk",
            "",
            false,
            "GET update_weights_from_disk",
        ),
        (
            Method::POST,
            "update_weights_from_disk/status",
            r#"{"flush_cache":true}"#,
            false,
            "multi-segment update_weights path",
        ),
        (
            Method::POST,
            "update_weight_version",
            r#"{"new_version":"3","flush_cache":true}"#,
            false,
            "update_weight_version does not flush",
        ),
        (
            Method::POST,
            "pause_generation",
            r#"{"flush_cache":true}"#,
            false,
            "unrelated route with flush_cache=true",
        ),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(format!("/workers/w1/engine/{path}"))
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{label}");
        let got = hook.take_flattened();
        if should_clear {
            assert_eq!(got, vec![ok.url.clone()], "{label}");
        } else {
            assert!(got.is_empty(), "{label} cleared unexpectedly: {got:?}");
        }
    }
}

#[tokio::test]
async fn engine_connection_flush_and_refit_clear_cache_on_success_only() {
    use crate::testing::FakeCacheClear;

    let ok_calls = FakeCalls::succeeding(2);
    let fail_calls = FakeCalls::answering(Ok(vec![RankReply {
        success: false,
        message: "busy".to_string(),
    }]));
    let hook = FakeCacheClear::new();
    let z1 = zmq_worker("z1", ok_calls);
    let z1_url = z1.url.clone();
    let z2 = zmq_worker("z2", fail_calls);
    let app = router::<()>(state_with_cache_clear(vec![z1, z2], 5, Arc::clone(&hook)));

    let resp = app
        .clone()
        .oneshot(
            Request::post("/workers/z1/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(hook.take_flattened(), vec![z1_url.clone()]);

    let resp = app
        .clone()
        .oneshot(
            Request::post("/workers/z1/engine/update_weights_from_disk")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model_path":"/ckpt","flush_cache":true}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(hook.take_flattened(), vec![z1_url]);

    let resp = app
        .clone()
        .oneshot(
            Request::post("/workers/z1/engine/update_weights_from_distributed")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"names":["w"],"flush_cache":false}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(hook.take_flattened().is_empty());

    let resp = app
        .oneshot(
            Request::post("/workers/z2/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(hook.take_flattened().is_empty());
}

#[tokio::test]
async fn dp_aware_single_worker_flush_clears_sibling_ranks_without_touching_non_dp_same_url() {
    use crate::testing::FakeCacheClear;

    let engine = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let other = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(
        vec![
            worker("r0", &format!("{}@0", engine.url), RuntimeType::Sglang),
            worker("r1", &format!("{}@1", engine.url), RuntimeType::Sglang),
            worker("plain", &engine.url, RuntimeType::Sglang),
            worker("o0", &format!("{}@0", other.url), RuntimeType::Sglang),
        ],
        5,
        Arc::clone(&hook),
    ));

    let resp = app
        .oneshot(
            Request::post("/workers/r1/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        hook.take_flattened(),
        vec![format!("{}@0", engine.url), format!("{}@1", engine.url)]
    );
}

#[tokio::test]
async fn trailing_slash_dp_flush_clears_exact_registered_sibling_urls() {
    use crate::testing::FakeCacheClear;

    let engine = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let hook = FakeCacheClear::new();
    let dp = |id: &str, rank: usize| {
        let mut w = worker(id, &format!("{}/@{rank}", engine.url), RuntimeType::Sglang);
        w.base_url = engine.url.clone();
        w.control_url = Some(engine.url.clone());
        w.is_dp_aware = true;
        w.dp_size = Some(2);
        w
    };
    let app = router::<()>(state_with_cache_clear(
        vec![dp("r0", 0), dp("r1", 1)],
        5,
        Arc::clone(&hook),
    ));

    let resp = app
        .oneshot(
            Request::post("/workers/r0/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        hook.take_flattened(),
        vec![format!("{}/@0", engine.url), format!("{}/@1", engine.url)],
        "trailing-slash DP siblings must be cleared under their exact registered URLs"
    );
}

#[tokio::test]
async fn partial_engine_connection_flush_clears_only_succeeded_dp_ranks() {
    use crate::testing::FakeCacheClear;

    let partial = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
        (
            Some(1),
            Ok(RankReply {
                success: false,
                message: "rank 1 busy".to_string(),
            }),
        ),
    ]));
    let mut r0 = zmq_worker("dp0", partial.clone());
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);
    let mut r1 = zmq_worker("dp1", partial);
    r1.url = "ipc:///tmp/smg-zmq/dp@1".to_string();
    r1.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r1.is_dp_aware = true;
    r1.dp_size = Some(2);

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(vec![r0, r1], 5, Arc::clone(&hook)));

    let resp = app
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        hook.take_flattened(),
        vec!["ipc:///tmp/smg-zmq/dp@0".to_string()],
        "succeeded DP rank 0 must be cleared even when rank 1 fails"
    );
}

#[tokio::test]
async fn timeout_on_peer_rank_still_clears_acknowledged_dp_rank() {
    use crate::testing::FakeCacheClear;

    let mixed = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
        (Some(1), Err(CallFailure::Timeout)),
    ]));
    let mut r0 = zmq_worker("dp0", mixed);
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(vec![r0], 5, Arc::clone(&hook)));

    let resp = app
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        hook.take_flattened(),
        vec!["ipc:///tmp/smg-zmq/dp@0".to_string()],
        "acknowledged DP rank 0 must be cleared before propagating rank 1 timeout"
    );
}

#[tokio::test]
async fn timeout_on_peer_rank_with_failing_cleanup_reports_both_errors() {
    use crate::testing::FakeCacheClear;

    let mixed = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
        (Some(1), Err(CallFailure::Timeout)),
    ]));
    let mut r0 = zmq_worker("dp0", mixed);
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);

    let hook = FakeCacheClear::failing("simulated cleanup panic");
    let app = router::<()>(state_with_cache_clear(vec![r0], 5, hook));

    let resp = app
        .clone()
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = json_body(resp).await;
    assert_eq!(body["error"], "cache_cleanup_failed");
    assert_eq!(body["cache_cleanup_error"], "simulated cleanup panic");
    assert_eq!(body["upstream_error"]["error"], "upstream_timeout");

    let fan = app
        .oneshot(
            Request::post("/engine/flush_cache?selector=engine%3Dtokenspeed")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fan.status(), StatusCode::MULTI_STATUS);
    let fbody = json_body(fan).await;
    assert_eq!(fbody["failed"][0]["error"], "upstream_timeout");
    let msg = fbody["failed"][0]["message"].as_str().unwrap();
    assert!(msg.contains("timed out"), "{msg}");
    assert!(msg.contains("simulated cleanup panic"), "{msg}");
}

#[tokio::test]
async fn unmapped_acknowledged_rank_reports_incomplete_cleanup_while_clearing_mapped_ranks() {
    use crate::testing::FakeCacheClear;

    let mixed = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: false,
                message: "rank 0 busy".to_string(),
            }),
        ),
        (
            Some(1),
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
        (
            None,
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
    ]));
    let mut r0 = zmq_worker("dp0", mixed.clone());
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);
    let mut r1 = zmq_worker("dp1", mixed);
    r1.url = "ipc:///tmp/smg-zmq/dp@1".to_string();
    r1.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r1.is_dp_aware = true;
    r1.dp_size = Some(2);

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(vec![r0, r1], 5, Arc::clone(&hook)));

    let resp = app
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = json_body(resp).await;
    assert_eq!(body["error"], "cache_cleanup_failed");
    assert_eq!(body["outcome"]["status"], 400);
    assert_eq!(
        hook.take_flattened(),
        vec!["ipc:///tmp/smg-zmq/dp@1".to_string()],
        "mapped rank 1 must still be cleared even when an unmapped peer also succeeded"
    );
}

#[tokio::test]
async fn non_flushing_partial_call_with_unmapped_rank_returns_engine_status_not_cleanup_error() {
    use crate::testing::FakeCacheClear;

    let mixed = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: false,
                message: "rank 0 busy".to_string(),
            }),
        ),
        (
            None,
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
    ]));
    let mut r0 = zmq_worker("dp0", mixed);
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(vec![r0], 5, Arc::clone(&hook)));

    let resp = app
        .oneshot(
            Request::post("/workers/dp0/engine/pause_generation")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(hook.take_flattened().is_empty());
}

#[tokio::test]
async fn unmapped_acknowledged_rank_with_inactive_hook_returns_engine_status() {
    use crate::testing::FakeCacheClear;

    let mixed = FakeCalls::answering_ranked(Ok(vec![
        (
            None,
            Ok(RankReply {
                success: false,
                message: "wide busy".to_string(),
            }),
        ),
        (
            None,
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
    ]));
    let mut r0 = zmq_worker("dp0", mixed);
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);

    let hook = FakeCacheClear::inactive();
    let app = router::<()>(state_with_cache_clear(vec![r0], 5, Arc::clone(&hook)));

    let resp = app
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(hook.take_flattened().is_empty());
}

#[tokio::test]
async fn partial_dp_flush_resolves_only_acknowledged_rank_without_listing_siblings() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::testing::FakeCacheClear;

    struct RankLookupView {
        workers: Vec<RlWorkerInfo>,
        all_calls: Arc<AtomicUsize>,
    }

    impl RlWorkerView for RankLookupView {
        fn list(&self) -> Vec<RlWorkerInfo> {
            self.workers.clone()
        }
        fn get(&self, id: &str) -> Option<RlWorkerInfo> {
            self.workers.iter().find(|w| w.id == id).cloned()
        }
        fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
            self.all_calls.fetch_add(1, Ordering::SeqCst);
            self.workers
                .iter()
                .filter(|w| w.is_dp_aware && w.base_url == base_url)
                .map(|w| w.url.clone())
                .collect()
        }
        fn dp_rank_url(&self, base_url: &str, rank: usize) -> Option<String> {
            let expected = format!("{base_url}@{rank}");
            self.workers
                .iter()
                .find(|w| w.is_dp_aware && w.url == expected)
                .map(|w| w.url.clone())
        }
    }

    let partial = FakeCalls::answering_ranked(Ok(vec![
        (
            Some(0),
            Ok(RankReply {
                success: true,
                message: String::new(),
            }),
        ),
        (
            Some(1),
            Ok(RankReply {
                success: false,
                message: "rank 1 busy".to_string(),
            }),
        ),
    ]));
    let mut r0 = zmq_worker("dp0", partial.clone());
    r0.url = "ipc:///tmp/smg-zmq/dp@0".to_string();
    r0.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r0.is_dp_aware = true;
    r0.dp_size = Some(2);
    let mut r1 = zmq_worker("dp1", partial);
    r1.url = "ipc:///tmp/smg-zmq/dp@1".to_string();
    r1.base_url = "ipc:///tmp/smg-zmq/dp".to_string();
    r1.is_dp_aware = true;
    r1.dp_size = Some(2);

    let all_calls = Arc::new(AtomicUsize::new(0));
    let hook = FakeCacheClear::new();
    let view = Arc::new(RankLookupView {
        workers: vec![r0, r1],
        all_calls: Arc::clone(&all_calls),
    });
    let cfg = RlConfig {
        enabled: true,
        control_timeout_secs: 5,
        fanout_concurrency: 4,
    };
    let state = Arc::new(
        RlState::new(view, cfg).with_cache_clear(Arc::clone(&hook) as Arc<dyn RlCacheClear>),
    );
    let resp = router::<()>(state)
        .oneshot(
            Request::post("/workers/dp0/engine/flush_cache")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        all_calls.load(Ordering::SeqCst),
        0,
        "partial flush must resolve acknowledged ranks directly without listing all DP siblings"
    );
    assert_eq!(
        hook.take_flattened(),
        vec!["ipc:///tmp/smg-zmq/dp@0".to_string()]
    );
}

#[tokio::test]
async fn dp_flush_falls_back_to_target_url_when_dp_rank_urls_omits_it() {
    use crate::testing::FakeCacheClear;

    struct MissingRankView(RlWorkerInfo);

    impl RlWorkerView for MissingRankView {
        fn list(&self) -> Vec<RlWorkerInfo> {
            vec![self.0.clone()]
        }
        fn get(&self, id: &str) -> Option<RlWorkerInfo> {
            (self.0.id == id).then(|| self.0.clone())
        }
        fn dp_rank_urls(&self, _base_url: &str) -> Vec<String> {
            Vec::new()
        }
        fn dp_rank_url(&self, _base_url: &str, _rank: usize) -> Option<String> {
            None
        }
    }

    let engine = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let target = worker("r0", &format!("{}@0", engine.url), RuntimeType::Sglang);
    let expected = target.url.clone();
    let hook = FakeCacheClear::new();
    let cfg = RlConfig {
        enabled: true,
        control_timeout_secs: 5,
        fanout_concurrency: 4,
    };
    let state = Arc::new(
        RlState::new(Arc::new(MissingRankView(target)), cfg)
            .with_cache_clear(Arc::clone(&hook) as Arc<dyn RlCacheClear>),
    );
    let resp = router::<()>(state)
        .oneshot(
            Request::post("/workers/r0/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(hook.take_flattened(), vec![expected]);
}

#[tokio::test]
async fn proxy_surfaces_cache_cleanup_failure_preserving_engine_outcome() {
    use crate::testing::FakeCacheClear;

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let hook = FakeCacheClear::failing("simulated cleanup panic");
    let app = router::<()>(state_with_cache_clear(
        vec![worker("w1", &ok.url, RuntimeType::Sglang)],
        5,
        hook,
    ));

    let resp = app
        .oneshot(
            Request::post("/workers/w1/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = json_body(resp).await;
    assert_eq!(body["error"], "cache_cleanup_failed");
    assert_eq!(body["cache_cleanup_error"], "simulated cleanup panic");
    assert_eq!(body["outcome"]["worker_id"], "w1");
    assert_eq!(body["outcome"]["status"], 200);
    assert_eq!(body["outcome"]["body"]["success"], true);
}

#[tokio::test]
async fn needs_clear_is_skipped_for_non_flushing_requests_and_checked_once_per_flush() {
    use crate::testing::FakeCacheClear;

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let zmq_ok = FakeCalls::succeeding(2);
    let zmq_fail = FakeCalls::answering(Ok(vec![RankReply {
        success: false,
        message: "busy".to_string(),
    }]));
    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(
        vec![
            worker("http1", &ok.url, RuntimeType::Sglang),
            zmq_worker("zmq1", zmq_ok),
            zmq_worker("zmq_fail", zmq_fail),
        ],
        5,
        Arc::clone(&hook),
    ));

    for (path, body) in [
        ("/workers/http1/engine/pause_generation", ""),
        (
            "/workers/http1/engine/update_weights_from_disk",
            r#"{"flush_cache":false}"#,
        ),
        ("/workers/zmq1/engine/pause_generation", "{}"),
        (
            "/workers/zmq1/engine/update_weights_from_disk",
            r#"{"flush_cache":false}"#,
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(
            resp.status().is_success(),
            "unexpected status for {path}: {}",
            resp.status()
        );
        assert_eq!(
            hook.take_needs_clear_calls(),
            0,
            "needs_clear must not run for {path}"
        );
    }

    for path in [
        "/workers/http1/engine/flush_cache",
        "/workers/zmq1/engine/flush_cache",
        "/workers/zmq_fail/engine/flush_cache",
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(
            resp.status().is_success() || path.contains("zmq_fail"),
            "unexpected status for {path}: {}",
            resp.status()
        );
        assert_eq!(
            hook.take_needs_clear_calls(),
            1,
            "needs_clear must run exactly once for flushing {path}"
        );
    }
}

#[tokio::test]
async fn duplicate_flush_cache_keys_follow_forwarded_last_value() {
    use crate::testing::FakeCacheClear;

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let zmq_calls = FakeCalls::succeeding(2);
    let z1 = zmq_worker("z1", Arc::clone(&zmq_calls));
    let z1_url = z1.url.clone();
    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(
        vec![worker("h1", &ok.url, RuntimeType::Sglang), z1],
        5,
        Arc::clone(&hook),
    ));

    for (wid, expected_url) in [("h1", ok.url.clone()), ("z1", z1_url)] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(format!("/workers/{wid}/engine/update_weights_from_disk"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model_path":"/ckpt","flush_cache":false,"flush_cache":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{wid} false->true");
        assert_eq!(
            hook.take_flattened(),
            vec![expected_url],
            "{wid} duplicate flush_cache ending in true must clear cache"
        );

        let resp = app
            .clone()
            .oneshot(
                Request::post(format!("/workers/{wid}/engine/update_weights_from_disk"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model_path":"/ckpt","flush_cache":true,"flush_cache":false}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{wid} true->false");
        assert!(
            hook.take_flattened().is_empty(),
            "{wid} duplicate flush_cache ending in false must not clear cache"
        );
    }

    let seen = zmq_calls.seen();
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0].1.as_ref().and_then(|v| v.get("flush_cache")),
        Some(&json!(true))
    );
    assert_eq!(
        seen[1].1.as_ref().and_then(|v| v.get("flush_cache")),
        Some(&json!(false))
    );
}

#[derive(Debug, Default)]
struct FailFastSpy {
    unranked: AtomicUsize,
    ranked: AtomicUsize,
}

#[async_trait::async_trait]
impl RlControlCalls for FailFastSpy {
    async fn call(
        &self,
        _method: &str,
        _body: Option<Value>,
        _timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure> {
        self.unranked.fetch_add(1, Ordering::SeqCst);
        Err(CallFailure::Failed("rank 1 input blocked".to_string()))
    }

    async fn call_ranked(
        &self,
        _method: &str,
        _body: Option<Value>,
        _timeout: Duration,
        _on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
    ) -> Result<Vec<RankedOutcome>, CallFailure> {
        self.ranked.fetch_add(1, Ordering::SeqCst);
        Ok(vec![
            (Some(0), Err(CallFailure::Timeout)),
            (
                Some(1),
                Err(CallFailure::Failed("rank 1 input blocked".to_string())),
            ),
        ])
    }
}

#[tokio::test]
async fn non_flushing_engine_connection_call_uses_unranked_fail_fast_path() {
    use crate::testing::FakeCacheClear;

    let spy = Arc::new(FailFastSpy::default());
    let mut z1 = worker("z1", "ipc:///tmp/smg-zmq/z1", RuntimeType::TokenSpeed);
    z1.connection_mode = ConnectionMode::Zmq;
    z1.control_url = None;
    z1.control_dial_url = None;
    z1.control_calls = Some(Arc::clone(&spy) as Arc<dyn RlControlCalls>);

    let hook = FakeCacheClear::new();
    let app = router::<()>(state_with_cache_clear(vec![z1], 5, Arc::clone(&hook)));

    for (path, body) in [
        ("/workers/z1/engine/pause_generation", "{}"),
        (
            "/workers/z1/engine/update_weights_from_disk",
            r#"{"flush_cache":false}"#,
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_GATEWAY,
            "{path} must report rank 1 transport error, not rank 0 timeout"
        );
        let body = json_body(resp).await;
        assert_eq!(body["error"], "upstream_unreachable");
        assert!(body["message"]
            .as_str()
            .unwrap_or_default()
            .contains("rank 1 input blocked"));
    }
    assert_eq!(spy.unranked.load(Ordering::SeqCst), 2);
    assert_eq!(spy.ranked.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn flushing_engine_connection_call_uses_unranked_fail_fast_path_when_cache_clear_inactive() {
    use crate::testing::FakeCacheClear;

    let spy = Arc::new(FailFastSpy::default());
    let mut z1 = worker("z1", "ipc:///tmp/smg-zmq/z1", RuntimeType::TokenSpeed);
    z1.connection_mode = ConnectionMode::Zmq;
    z1.control_url = None;
    z1.control_dial_url = None;
    z1.control_calls = Some(Arc::clone(&spy) as Arc<dyn RlControlCalls>);

    let hook = FakeCacheClear::inactive();
    let app = router::<()>(state_with_cache_clear(vec![z1], 5, Arc::clone(&hook)));

    for (path, body) in [
        ("/workers/z1/engine/flush_cache", "{}"),
        (
            "/workers/z1/engine/update_weights_from_disk",
            r#"{"model_path":"/ckpt"}"#,
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::BAD_GATEWAY,
            "{path} must fail fast via unranked call when needs_clear() is false"
        );
        let body = json_body(resp).await;
        assert_eq!(body["error"], "upstream_unreachable");
        assert!(body["message"]
            .as_str()
            .unwrap_or_default()
            .contains("rank 1 input blocked"));
    }
    assert_eq!(spy.unranked.load(Ordering::SeqCst), 2);
    assert_eq!(spy.ranked.load(Ordering::SeqCst), 0);
    assert_eq!(hook.take_needs_clear_calls(), 2);
    assert!(hook.flattened().is_empty());
}

#[tokio::test]
async fn disconnect_while_peer_rank_pending_still_clears_acknowledged_dp_rank() {
    use std::sync::Mutex;

    use futures::channel::oneshot;

    use crate::{calls::RankedOutcome, fanout::run_fanout};

    struct BlockingPeerCalls {
        ack_sent: Mutex<Option<oneshot::Sender<()>>>,
    }

    impl std::fmt::Debug for BlockingPeerCalls {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("BlockingPeerCalls")
        }
    }

    #[async_trait::async_trait]
    impl RlControlCalls for BlockingPeerCalls {
        async fn call(
            &self,
            _method: &str,
            _body: Option<Value>,
            _timeout: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            std::future::pending().await
        }

        async fn call_ranked(
            &self,
            _method: &str,
            _body: Option<Value>,
            _timeout: Duration,
            on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
        ) -> Result<Vec<RankedOutcome>, CallFailure> {
            on_rank_ok(Some(0));
            if let Some(tx) = self.ack_sent.lock().unwrap().take() {
                let _ = tx.send(());
            }
            std::future::pending().await
        }
    }

    struct NotifyingCacheClear {
        cleared: Mutex<Vec<String>>,
        done: Mutex<Option<oneshot::Sender<()>>>,
    }

    #[async_trait::async_trait]
    impl RlCacheClear for NotifyingCacheClear {
        async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) -> Result<(), String> {
            self.cleared.lock().unwrap().extend(worker_urls);
            if let Some(tx) = self.done.lock().unwrap().take() {
                let _ = tx.send(());
            }
            Ok(())
        }
    }

    for via_fanout in [false, true] {
        let (ack_tx, ack_rx) = oneshot::channel();
        let (done_tx, done_rx) = oneshot::channel();
        let calls = Arc::new(BlockingPeerCalls {
            ack_sent: Mutex::new(Some(ack_tx)),
        });
        let mut r0 = worker("dp0", "ipc:///tmp/smg-zmq/dp@0", RuntimeType::TokenSpeed);
        r0.connection_mode = ConnectionMode::Zmq;
        r0.control_url = None;
        r0.control_dial_url = None;
        r0.control_calls = Some(Arc::clone(&calls) as Arc<dyn RlControlCalls>);
        r0.dp_size = Some(2);
        let mut r1 = worker("dp1", "ipc:///tmp/smg-zmq/dp@1", RuntimeType::TokenSpeed);
        r1.connection_mode = ConnectionMode::Zmq;
        r1.control_url = None;
        r1.control_dial_url = None;
        r1.control_calls = Some(calls);
        r1.dp_size = Some(2);

        let hook = Arc::new(NotifyingCacheClear {
            cleared: Mutex::new(Vec::new()),
            done: Mutex::new(Some(done_tx)),
        });
        let cfg = RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        };
        let state = Arc::new(
            RlState::new(Arc::new(FakeView(vec![r0.clone(), r1])), cfg)
                .with_cache_clear(Arc::clone(&hook) as Arc<dyn RlCacheClear>),
        );

        if via_fanout {
            let req = ProxyRequest::from_parts(
                Method::POST,
                "flush_cache",
                None,
                &HeaderMap::new(),
                Bytes::from_static(b"{}"),
            )
            .unwrap();
            let fut = run_fanout(&state, vec![r0], &req);
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("fan-out must remain blocked on rank 1"),
                res = ack_rx => res.expect("rank 0 ack delivered"),
            }
            // Dropping `fut` simulates a client disconnect mid-fan-out.
        } else {
            let app = router::<()>(state);
            let fut = app.oneshot(
                Request::post("/workers/dp0/engine/flush_cache")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            );
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("proxy call must remain blocked on rank 1"),
                res = ack_rx => res.expect("rank 0 ack delivered"),
            }
            // Dropping `fut` simulates a client disconnect mid-proxy.
        }

        tokio::time::timeout(Duration::from_millis(500), done_rx)
            .await
            .expect("confirmed rank 0 cleanup must complete after caller disconnect")
            .expect("notified");
        assert_eq!(
            *hook.cleared.lock().unwrap(),
            vec!["ipc:///tmp/smg-zmq/dp@0".to_string()],
            "via_fanout={via_fanout}"
        );
    }
}

#[tokio::test]
async fn mid_call_cache_clear_activation_clears_acknowledged_zmq_ranks() {
    use std::sync::atomic::AtomicBool;

    use futures::channel::oneshot;

    struct ReloadableCacheClear {
        active: AtomicBool,
        cleared: Mutex<Vec<String>>,
        done: Mutex<Option<oneshot::Sender<()>>>,
    }

    impl ReloadableCacheClear {
        fn new(done: Option<oneshot::Sender<()>>) -> Arc<Self> {
            Arc::new(Self {
                active: AtomicBool::new(false),
                cleared: Mutex::new(Vec::new()),
                done: Mutex::new(done),
            })
        }

        fn cleared_sorted(&self) -> Vec<String> {
            let mut urls = self.cleared.lock().unwrap().clone();
            urls.sort();
            urls
        }
    }

    #[async_trait::async_trait]
    impl RlCacheClear for ReloadableCacheClear {
        async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) -> Result<(), String> {
            self.cleared.lock().unwrap().extend(worker_urls);
            if let Some(tx) = self.done.lock().unwrap().take() {
                let _ = tx.send(());
            }
            Ok(())
        }

        fn needs_clear(&self) -> bool {
            self.active.load(Ordering::SeqCst)
        }

        fn may_activate_clear(&self, _worker: &RlWorkerInfo) -> bool {
            true
        }
    }

    type ReleaseRx = oneshot::Receiver<Result<Vec<RankedOutcome>, CallFailure>>;

    struct GatedCalls {
        early_ok_ranks: Vec<Option<usize>>,
        started: Mutex<Option<oneshot::Sender<()>>>,
        release: Mutex<Option<ReleaseRx>>,
    }

    impl std::fmt::Debug for GatedCalls {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("GatedCalls")
        }
    }

    #[async_trait::async_trait]
    impl RlControlCalls for GatedCalls {
        async fn call(
            &self,
            _method: &str,
            _body: Option<Value>,
            _timeout: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let Some(rx) = self.release.lock().unwrap().take() else {
                return std::future::pending().await;
            };
            rx.await
                .expect("release")?
                .into_iter()
                .map(|(_, res)| res)
                .collect()
        }

        async fn call_ranked(
            &self,
            _method: &str,
            _body: Option<Value>,
            _timeout: Duration,
            on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
        ) -> Result<Vec<RankedOutcome>, CallFailure> {
            for &rank in &self.early_ok_ranks {
                on_rank_ok(rank);
            }
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let Some(rx) = self.release.lock().unwrap().take() else {
                return std::future::pending().await;
            };
            let outcomes = rx.await.expect("release")?;
            for (rank, res) in &outcomes {
                if matches!(res, Ok(reply) if reply.success) && !self.early_ok_ranks.contains(rank)
                {
                    on_rank_ok(*rank);
                }
            }
            Ok(outcomes)
        }
    }

    let app_for = |calls: Arc<dyn RlControlCalls>, hook: Arc<ReloadableCacheClear>| {
        let mut r0 = worker("dp0", "ipc:///tmp/smg-zmq/dp@0", RuntimeType::TokenSpeed);
        r0.connection_mode = ConnectionMode::Zmq;
        r0.control_url = None;
        r0.control_dial_url = None;
        r0.control_calls = Some(Arc::clone(&calls));
        r0.dp_size = Some(2);
        let mut r1 = worker("dp1", "ipc:///tmp/smg-zmq/dp@1", RuntimeType::TokenSpeed);
        r1.connection_mode = ConnectionMode::Zmq;
        r1.control_url = None;
        r1.control_dial_url = None;
        r1.control_calls = Some(calls);
        r1.dp_size = Some(2);
        let cfg = RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        };
        router::<()>(Arc::new(
            RlState::new(Arc::new(FakeView(vec![r0, r1])), cfg)
                .with_cache_clear(hook as Arc<dyn RlCacheClear>),
        ))
    };

    // Full success after mid-call activation clears both DP ranks.
    {
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let calls = Arc::new(GatedCalls {
            early_ok_ranks: Vec::new(),
            started: Mutex::new(Some(started_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let hook = ReloadableCacheClear::new(None);
        let app = app_for(calls, Arc::clone(&hook));
        let (resp, ()) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/update_weights_from_disk")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model_path":"/ckpt"}"#))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("call started");
                hook.active.store(true, Ordering::SeqCst);
                release_tx
                    .send(Ok(vec![
                        (
                            Some(0),
                            Ok(RankReply {
                                success: true,
                                message: String::new(),
                            }),
                        ),
                        (
                            Some(1),
                            Ok(RankReply {
                                success: true,
                                message: String::new(),
                            }),
                        ),
                    ]))
                    .unwrap();
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            hook.cleared_sorted(),
            vec![
                "ipc:///tmp/smg-zmq/dp@0".to_string(),
                "ipc:///tmp/smg-zmq/dp@1".to_string(),
            ],
            "full-success refit must clear both DP ranks when needs_clear activates mid-call"
        );
    }

    // Partial ack (both when activation precedes rank 0 ack and when rank 0 acks before activation)
    // clears only rank 0 when rank 1 times out.
    for early_ok_ranks in [vec![], vec![Some(0)]] {
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let calls = Arc::new(GatedCalls {
            early_ok_ranks: early_ok_ranks.clone(),
            started: Mutex::new(Some(started_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let hook = ReloadableCacheClear::new(None);
        let app = app_for(calls, Arc::clone(&hook));
        let (resp, ()) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/flush_cache")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("call started");
                hook.active.store(true, Ordering::SeqCst);
                release_tx
                    .send(Ok(vec![
                        (
                            Some(0),
                            Ok(RankReply {
                                success: true,
                                message: String::new(),
                            }),
                        ),
                        (Some(1), Err(CallFailure::Timeout)),
                    ]))
                    .unwrap();
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            hook.cleared_sorted(),
            vec!["ipc:///tmp/smg-zmq/dp@0".to_string()],
            "partial refit (early={early_ok_ranks:?}) must clear only acknowledged rank 0"
        );
    }

    // Disconnect after rank 0 acked before activation still clears rank 0 once activated.
    {
        let (started_tx, started_rx) = oneshot::channel();
        let (done_tx, done_rx) = oneshot::channel();
        let calls = Arc::new(GatedCalls {
            early_ok_ranks: vec![Some(0)],
            started: Mutex::new(Some(started_tx)),
            release: Mutex::new(None),
        });
        let hook = ReloadableCacheClear::new(Some(done_tx));
        let app = app_for(calls, Arc::clone(&hook));
        {
            let fut = app.oneshot(
                Request::post("/workers/dp0/engine/flush_cache")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            );
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("call must remain blocked on rank 1"),
                res = started_rx => res.expect("rank 0 ack delivered"),
            }
            hook.active.store(true, Ordering::SeqCst);
        }
        tokio::time::timeout(Duration::from_millis(500), done_rx)
            .await
            .expect("deferred rank 0 cleanup must run on disconnect after mid-call activation")
            .expect("notified");
        assert_eq!(
            hook.cleared_sorted(),
            vec!["ipc:///tmp/smg-zmq/dp@0".to_string()]
        );
    }

    // Staying inactive throughout a reloadable call performs zero clears and ignores unmapped ranks.
    {
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let calls = Arc::new(GatedCalls {
            early_ok_ranks: Vec::new(),
            started: Mutex::new(Some(started_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let hook = ReloadableCacheClear::new(None);
        let app = app_for(calls, Arc::clone(&hook));
        let (resp, ()) = tokio::join!(
            app.oneshot(
                Request::post("/workers/dp0/engine/flush_cache")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            ),
            async {
                started_rx.await.expect("call started");
                release_tx
                    .send(Ok(vec![
                        (
                            Some(0),
                            Ok(RankReply {
                                success: true,
                                message: String::new(),
                            }),
                        ),
                        (
                            None,
                            Ok(RankReply {
                                success: true,
                                message: String::new(),
                            }),
                        ),
                        (
                            None,
                            Ok(RankReply {
                                success: false,
                                message: "busy".to_string(),
                            }),
                        ),
                    ]))
                    .unwrap();
            }
        );
        let resp = resp.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(hook.cleared_sorted().is_empty());
    }
}

#[tokio::test]
async fn incremental_cache_clear_deduplicates_and_drains_deferred_urls() {
    use std::sync::atomic::AtomicBool;

    struct DeferredHook {
        active: AtomicBool,
        cleared: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl RlCacheClear for DeferredHook {
        async fn clear_cache_for_workers(&self, worker_urls: Vec<String>) -> Result<(), String> {
            self.cleared.lock().unwrap().extend(worker_urls);
            Ok(())
        }

        fn needs_clear(&self) -> bool {
            self.active.load(Ordering::SeqCst)
        }
    }

    let rank_count = 512usize;
    let hook = Arc::new(DeferredHook {
        active: AtomicBool::new(false),
        cleared: Mutex::new(Vec::new()),
    });
    let mut pending = IncrementalCacheClear::new(Arc::clone(&hook) as Arc<dyn RlCacheClear>, false);
    for rank in 0..rank_count {
        let url = format!("ipc:///tmp/smg-zmq/dp@{rank}");
        pending.record_url(url.clone());
        pending.record_url(url);
    }
    assert_eq!(pending.deferred_urls.len(), rank_count);
    assert!(hook.cleared.lock().unwrap().is_empty());

    hook.active.store(true, Ordering::SeqCst);
    assert!(pending.is_active());
    assert!(pending.deferred_urls.is_empty());
    assert_eq!(pending.finish(Vec::new(), false).await, None);

    let mut cleared = hook.cleared.lock().unwrap().clone();
    cleared.sort();
    let mut expected: Vec<String> = (0..rank_count)
        .map(|rank| format!("ipc:///tmp/smg-zmq/dp@{rank}"))
        .collect();
    expected.sort();
    assert_eq!(cleared, expected);

    // Staying inactive discards every deferred URL with zero clears.
    let inactive_hook = Arc::new(DeferredHook {
        active: AtomicBool::new(false),
        cleared: Mutex::new(Vec::new()),
    });
    let mut inactive =
        IncrementalCacheClear::new(Arc::clone(&inactive_hook) as Arc<dyn RlCacheClear>, false);
    for rank in 0..rank_count {
        inactive.record_url(format!("ipc:///tmp/smg-zmq/dp@{rank}"));
    }
    assert_eq!(inactive.deferred_urls.len(), rank_count);
    assert_eq!(inactive.finish(Vec::new(), false).await, None);
    assert!(inactive_hook.cleared.lock().unwrap().is_empty());
}
