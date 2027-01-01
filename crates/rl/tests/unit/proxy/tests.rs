use std::sync::Arc;

use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use openai_protocol::worker::{ConnectionMode, RuntimeType};
use serde_json::json;
use tower::ServiceExt;

use super::*;
use crate::{
    calls::{CallFailure, RankReply},
    config::RlConfig,
    router,
    testing::{capture_warnings, test_client, worker, zmq_worker, FakeCalls, FakeEngine, FakeView},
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

#[test]
fn non_json_media_type_with_json_parameter_stays_text() {
    for raw in [
        "text/plain; name=report.JSON",
        "text/plain; name=report.json",
        "application/+json",
        "/json",
    ] {
        let ct = HeaderValue::from_static(raw);
        let (v, truncated) = parse_body(Some(&ct), b"42", false);
        assert!(!truncated);
        assert_eq!(v, json!("42"), "non-JSON media type {raw} must stay text");
    }
}

#[test]
fn mixed_case_json_and_plus_json_media_types_parse_as_json() {
    let ct = HeaderValue::from_static("Application/Problem+JSON; charset=utf-8");
    let (v, truncated) = parse_body(Some(&ct), br#"{"success":false}"#, false);
    assert!(!truncated);
    assert_eq!(
        v,
        json!({"success": false}),
        "Application/Problem+JSON; charset=utf-8 must parse as JSON"
    );

    let ct = HeaderValue::from_static("APPLICATION/JSON");
    let (v, truncated) = parse_body(Some(&ct), br#"{"ok":1}"#, false);
    assert!(!truncated);
    assert_eq!(v, json!({"ok": 1}), "APPLICATION/JSON must parse as JSON");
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
async fn multi_rank_engine_connection_partial_flush_clears_only_succeeded_dp_ranks() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };

    use async_trait::async_trait;

    use crate::{calls::RlControlCalls, view::RlWorkerView};

    #[derive(Debug)]
    struct RankCalls {
        answer: Result<Vec<RankReply>, CallFailure>,
        ok_ranks: Vec<Option<usize>>,
    }

    #[async_trait]
    impl RlControlCalls for RankCalls {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            self.answer.clone()
        }

        async fn call_ranks(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
            ok: &mut Option<Vec<Option<usize>>>,
        ) -> Result<Vec<RankReply>, CallFailure> {
            *ok = Some(self.ok_ranks.clone());
            self.answer.clone()
        }
    }

    struct CountingView {
        workers: Vec<RlWorkerInfo>,
        list_calls: Arc<AtomicUsize>,
    }

    impl RlWorkerView for CountingView {
        fn list(&self) -> Vec<RlWorkerInfo> {
            self.list_calls.fetch_add(1, Ordering::Relaxed);
            self.workers.clone()
        }

        fn get(&self, id: &str) -> Option<RlWorkerInfo> {
            self.workers.iter().find(|w| w.id == id).cloned()
        }

        fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
            self.workers
                .iter()
                .filter(|w| w.is_dp_aware && w.base_url == base_url)
                .map(|w| w.url.clone())
                .collect()
        }
    }

    let make_dp = |calls: Arc<dyn RlControlCalls>| -> Vec<RlWorkerInfo> {
        ["0", "1"]
            .into_iter()
            .map(|r| {
                let mut w = worker(
                    &format!("r{r}"),
                    &format!("ipc:///tmp/ts.ipc@{r}"),
                    RuntimeType::TokenSpeed,
                );
                w.connection_mode = ConnectionMode::Zmq;
                w.control_url = None;
                w.control_calls = Some(Arc::clone(&calls));
                w
            })
            .collect()
    };

    let run = |workers: Vec<RlWorkerInfo>, uri: &str, body: &str| {
        let uri = uri.to_string();
        let body = body.to_string();
        async move {
            let list_calls = Arc::new(AtomicUsize::new(0));
            let seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
            let st = Arc::new(RlState::new(
                Arc::new(CountingView {
                    workers,
                    list_calls: Arc::clone(&list_calls),
                }),
                RlConfig {
                    enabled: true,
                    control_timeout_secs: 5,
                    fanout_concurrency: 4,
                },
            ));
            let s = Arc::clone(&seen);
            st.set_cache_flush_hook(Arc::new(move |mut urls| {
                let s = Arc::clone(&s);
                Box::pin(async move {
                    urls.sort();
                    s.lock().unwrap().push(urls);
                    Ok(())
                })
            }));
            let resp = router::<()>(st)
                .oneshot(
                    Request::post(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            let flushed = seen.lock().unwrap().clone();
            (resp.status(), flushed, list_calls.load(Ordering::Relaxed))
        }
    };

    let partial = Arc::new(RankCalls {
        answer: Ok(vec![
            RankReply {
                success: true,
                message: String::new(),
            },
            RankReply {
                success: false,
                message: "busy".to_string(),
            },
        ]),
        ok_ranks: vec![Some(0)],
    });
    let (status, flushed, lists) = run(
        make_dp(partial.clone()),
        "/workers/r1/engine/flush_cache",
        "{}",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(flushed, vec![vec!["ipc:///tmp/ts.ipc@0"]]);
    assert_eq!(lists, 0, "partial flush must use keyed dp_rank_urls");

    let (status, flushed, _) = run(
        make_dp(partial.clone()),
        "/engine/flush_cache?selector=engine%3Dtokenspeed",
        "{}",
    )
    .await;
    assert_eq!(status, StatusCode::MULTI_STATUS);
    assert_eq!(flushed, vec![vec!["ipc:///tmp/ts.ipc@0"]]);

    let (status, flushed, _) = run(
        make_dp(partial.clone()),
        "/workers/r0/engine/update_weights_from_disk",
        r#"{"flush_cache":false}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(flushed.is_empty());

    let mut unranked = worker("u0", "ipc:///tmp/u.ipc", RuntimeType::TokenSpeed);
    unranked.connection_mode = ConnectionMode::Zmq;
    unranked.control_url = None;
    unranked.control_calls = Some(partial);
    let (status, flushed, _) = run(vec![unranked], "/workers/u0/engine/flush_cache", "{}").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(flushed, vec![vec!["ipc:///tmp/u.ipc"]]);

    let all_refused = Arc::new(RankCalls {
        answer: Ok(vec![
            RankReply {
                success: false,
                message: "busy 0".to_string(),
            },
            RankReply {
                success: false,
                message: "busy 1".to_string(),
            },
        ]),
        ok_ranks: vec![],
    });
    let (status, flushed, _) =
        run(make_dp(all_refused), "/workers/r0/engine/flush_cache", "{}").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        flushed.is_empty(),
        "all-refused flush must not clear any rank"
    );

    let timed_out = Arc::new(RankCalls {
        answer: Err(CallFailure::Timeout),
        ok_ranks: vec![Some(0)],
    });
    let (status, flushed, lists) =
        run(make_dp(timed_out), "/workers/r0/engine/flush_cache", "{}").await;
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        flushed,
        vec![vec!["ipc:///tmp/ts.ipc@0", "ipc:///tmp/ts.ipc@1"]],
        "timeout conservatively clears both confirmed and timed-out ranks"
    );
    assert_eq!(lists, 0);

    // Unattributed confirmation on a DP-aware worker keeps the guard armed to clear all ranks.
    let unattributed = Arc::new(RankCalls {
        answer: Ok(vec![
            RankReply {
                success: true,
                message: String::new(),
            },
            RankReply {
                success: false,
                message: "busy".to_string(),
            },
        ]),
        ok_ranks: vec![None],
    });
    let (status, flushed, lists) = run(
        make_dp(unattributed),
        "/workers/r0/engine/flush_cache",
        "{}",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        flushed,
        vec![vec!["ipc:///tmp/ts.ipc@0", "ipc:///tmp/ts.ipc@1"]],
        "unattributed confirmation must conservatively clear all DP ranks"
    );
    assert_eq!(lists, 0);

    // Default RlControlCalls::call_ranks (call-only impl) must still conservatively clear partial
    // flushes for both DP-aware and unranked workers.
    let default_partial = FakeCalls::answering(Ok(vec![
        RankReply {
            success: true,
            message: String::new(),
        },
        RankReply {
            success: false,
            message: "busy".to_string(),
        },
    ]));
    let (status, flushed, _) = run(
        make_dp(default_partial.clone()),
        "/workers/r0/engine/flush_cache",
        "{}",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        flushed,
        vec![vec!["ipc:///tmp/ts.ipc@0", "ipc:///tmp/ts.ipc@1"]],
        "default call_ranks must preserve partial flush cleanup on DP group"
    );
    let mut unranked_default = worker("ud0", "ipc:///tmp/ud.ipc", RuntimeType::TokenSpeed);
    unranked_default.connection_mode = ConnectionMode::Zmq;
    unranked_default.control_url = None;
    unranked_default.control_calls = Some(default_partial);
    let (status, flushed, _) = run(
        vec![unranked_default],
        "/workers/ud0/engine/flush_cache",
        "{}",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        flushed,
        vec![vec!["ipc:///tmp/ud.ipc"]],
        "default call_ranks must preserve partial flush cleanup on unranked worker"
    );
}

#[test]
fn partial_flush_cleanup_warning_names_confirmed_dp_rank() {
    use async_trait::async_trait;

    use crate::calls::RlControlCalls;

    #[derive(Debug)]
    struct Rank0Ok;
    #[async_trait]
    impl RlControlCalls for Rank0Ok {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            Ok(vec![
                RankReply {
                    success: true,
                    message: String::new(),
                },
                RankReply {
                    success: false,
                    message: "busy".to_string(),
                },
            ])
        }

        async fn call_ranks(
            &self,
            m: &str,
            b: Option<Value>,
            t: Duration,
            ok: &mut Option<Vec<Option<usize>>>,
        ) -> Result<Vec<RankReply>, CallFailure> {
            *ok = Some(vec![Some(0)]);
            self.call(m, b, t).await
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let calls: Arc<dyn RlControlCalls> = Arc::new(Rank0Ok);
    let workers: Vec<RlWorkerInfo> = ["0", "1"]
        .into_iter()
        .map(|r| {
            let mut w = worker(
                &format!("r{r}"),
                &format!("ipc:///tmp/ts.ipc@{r}"),
                RuntimeType::TokenSpeed,
            );
            w.connection_mode = ConnectionMode::Zmq;
            w.control_url = None;
            w.control_calls = Some(Arc::clone(&calls));
            w
        })
        .collect();
    let st = state(workers, 5);
    st.set_cache_flush_hook(Arc::new(|_| {
        Box::pin(async { Err("cleanup boom".to_string()) })
    }));
    let joined = capture_warnings(|| {
        rt.block_on(async {
            let resp = router::<()>(st)
                .oneshot(
                    Request::post("/workers/r1/engine/flush_cache")
                        .header("content-type", "application/json")
                        .body(Body::from("{}"))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        });
    });
    assert!(
        joined.contains("r1@rank0") && !joined.contains("ipc://"),
        "cleanup failure warning must identify confirmed rank without leaking URL: {joined}"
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

#[derive(Debug)]
struct ParkControlCall {
    started: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl RlControlCalls for ParkControlCall {
    async fn call(
        &self,
        _: &str,
        _: Option<Value>,
        _: Duration,
    ) -> Result<Vec<RankReply>, CallFailure> {
        self.started.notify_one();
        std::future::pending().await
    }
}

type RecordedFlushes = Arc<std::sync::Mutex<Vec<Vec<String>>>>;

fn recording_hook() -> (
    crate::CacheFlushHook,
    RecordedFlushes,
    Arc<tokio::sync::Notify>,
) {
    use std::sync::Mutex;

    use tokio::sync::Notify;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let notify = Arc::new(Notify::new());
    let hook: crate::CacheFlushHook = {
        let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
        Arc::new(move |mut urls: Vec<String>| {
            let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                notify.notify_one();
                Ok(())
            })
        })
    };
    (hook, seen, notify)
}

async fn wait_for_flush_count(
    seen: &std::sync::Mutex<Vec<Vec<String>>>,
    notify: &tokio::sync::Notify,
    want: usize,
    msg: &str,
) {
    use tokio::time::{timeout_at, Instant as TokioInstant};

    let deadline = TokioInstant::now() + Duration::from_secs(5);
    while seen.lock().unwrap().len() < want {
        let notified = notify.notified();
        if seen.lock().unwrap().len() >= want {
            break;
        }
        timeout_at(deadline, notified).await.expect(msg);
    }
}

async fn drain_runtime_tasks() {
    #[expect(clippy::disallowed_methods, reason = "test barrier for spawned flush")]
    tokio::spawn(async {}).await.unwrap();
}

#[expect(clippy::disallowed_methods, reason = "test stub server")]
async fn start_parking_http() -> (String, Arc<tokio::sync::Notify>) {
    use std::future::pending;

    use axum::routing::any;
    use tokio::{net::TcpListener, sync::Notify};

    let arrived = Arc::new(Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().route(
        "/{*path}",
        any({
            let arrived = Arc::clone(&arrived);
            move || {
                let arrived = Arc::clone(&arrived);
                async move {
                    arrived.notify_one();
                    pending::<StatusCode>().await
                }
            }
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), arrived)
}

#[expect(clippy::disallowed_methods, reason = "test stub server")]
async fn start_truncated_chunked_http(
    status_line: &'static str,
    park_after_chunk: bool,
) -> (String, Arc<tokio::sync::Notify>) {
    use std::{future::pending, io::ErrorKind};

    use tokio::{net::TcpListener, sync::Notify};

    let body_sent = Arc::new(Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let sent_notify = Arc::clone(&body_sent);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let sent_notify = Arc::clone(&sent_notify);
            tokio::spawn(async move {
                let mut buf = [0u8; 512];
                loop {
                    if stream.readable().await.is_err() {
                        return;
                    }
                    match stream.try_read(&mut buf) {
                        Ok(0) => return,
                        Ok(_) => break,
                        Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                        Err(_) => return,
                    }
                }
                let head = format!(
                    "HTTP/1.1 {status_line}\r\nTransfer-Encoding: chunked\r\n\r\n1\r\n{{\r\n"
                );
                let mut written = 0;
                while written < head.len() {
                    if stream.writable().await.is_err() {
                        return;
                    }
                    match stream.try_write(&head.as_bytes()[written..]) {
                        Ok(n) => written += n,
                        Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                        Err(_) => return,
                    }
                }
                sent_notify.notify_one();
                if park_after_chunk {
                    let _keep = stream;
                    pending::<()>().await;
                }
            });
        }
    });
    (format!("http://{addr}"), body_sent)
}

#[tokio::test]
async fn single_worker_inflight_cancel_flushes_http_and_zmq_and_expands_dp_ranks() {
    use tokio::sync::Notify;

    let (park_url, arrived) = start_parking_http().await;
    let (stream_url, body_started) = start_truncated_chunked_http("200 OK", true).await;
    let zmq_started = Arc::new(Notify::new());
    let mut zmq = worker("z1", "ipc:///tmp/smg-zmq/z1", RuntimeType::TokenSpeed);
    (zmq.connection_mode, zmq.control_url) = (ConnectionMode::Zmq, None);
    zmq.control_calls = Some(Arc::new(ParkControlCall {
        started: Arc::clone(&zmq_started),
    }));

    let (hook, seen, notify) = recording_hook();
    let workers = vec![
        worker("r0", &format!("{park_url}@0"), RuntimeType::Sglang),
        worker("r1", &format!("{park_url}@1"), RuntimeType::Sglang),
        worker("refit", &park_url, RuntimeType::Sglang),
        worker("stream200", &stream_url, RuntimeType::Sglang),
        zmq,
    ];
    let st = state(workers, 5);
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    let mut dp_fut = Box::pin(
        app.clone().oneshot(
            Request::post("/workers/r0/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        ),
    );
    tokio::select! {
        _ = &mut dp_fut => panic!("parking HTTP stub must stay pending"),
        () = arrived.notified() => {}
    }
    drop(dp_fut);
    wait_for_flush_count(
        &seen,
        &notify,
        1,
        "in-flight HTTP DP flush cancel must schedule cleanup",
    )
    .await;
    assert_eq!(
        seen.lock().unwrap()[0],
        vec![format!("{park_url}@0"), format!("{park_url}@1")]
    );

    let mut refit_fut = Box::pin(
        app.clone().oneshot(
            Request::post("/workers/refit/engine/update_weights_from_disk")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"model_path":"/ckpt"}"#))
                .unwrap(),
        ),
    );
    tokio::select! {
        _ = &mut refit_fut => panic!("parking refit must stay pending"),
        () = arrived.notified() => {}
    }
    drop(refit_fut);
    wait_for_flush_count(
        &seen,
        &notify,
        2,
        "in-flight HTTP refit cancel must schedule cleanup",
    )
    .await;
    assert_eq!(seen.lock().unwrap()[1], vec![park_url.clone()]);

    let mut body_fut = Box::pin(
        app.clone().oneshot(
            Request::post("/workers/stream200/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        ),
    );
    tokio::select! {
        _ = &mut body_fut => panic!("streaming 200 body must stay pending"),
        () = body_started.notified() => {}
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut body_fut)
            .await
            .is_err(),
        "streaming 200 body must stay pending"
    );
    drop(body_fut);
    wait_for_flush_count(
        &seen,
        &notify,
        3,
        "cancel while reading 200 response body must schedule cleanup",
    )
    .await;
    assert_eq!(seen.lock().unwrap()[2], vec![stream_url]);

    let mut zmq_fut = Box::pin(
        app.oneshot(
            Request::post("/workers/z1/engine/update_weights_from_distributed")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"flush_cache":true}"#))
                .unwrap(),
        ),
    );
    tokio::select! {
        _ = &mut zmq_fut => panic!("parking ZMQ call must stay pending"),
        () = zmq_started.notified() => {}
    }
    drop(zmq_fut);
    wait_for_flush_count(
        &seen,
        &notify,
        4,
        "in-flight ZMQ refit cancel must schedule cleanup",
    )
    .await;
    assert_eq!(seen.lock().unwrap()[3], vec!["ipc:///tmp/smg-zmq/z1"]);
}

#[tokio::test]
async fn single_worker_2xx_flushes_once_and_refusals_or_pre_dispatch_do_not_flush() {
    let ok_http = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let err_500 = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({"e": 1}), 0).await;
    let body_false = FakeEngine::start(StatusCode::OK, json!({"success": false}), 0).await;
    let (park_url, arrived) = start_parking_http().await;
    let (stream_500_url, _body_500_started) =
        start_truncated_chunked_http("500 Internal Server Error", false).await;

    let mut no_ctl = worker("no-ctl", "grpc://no-ctl:30000", RuntimeType::Sglang);
    (no_ctl.connection_mode, no_ctl.control_url) = (ConnectionMode::Grpc, None);

    let mut bad_client = worker("bad-cli", "grpc://bad-cli:30000", RuntimeType::TokenSpeed);
    bad_client.connection_mode = ConnectionMode::Grpc;
    bad_client.control_url = Some("http://ctl:1".to_string());
    bad_client.control_client = Err("bad CA".to_string());

    let mut keyed_plain = worker("keyed", "grpc://keyed:30000", RuntimeType::TokenSpeed);
    keyed_plain.connection_mode = ConnectionMode::Grpc;
    keyed_plain.api_key = Some("secret".to_string());
    keyed_plain.control_url = Some(ok_http.url.clone());

    let zmq_ok = zmq_worker("z-ok", FakeCalls::succeeding(1));
    let zmq_refused = zmq_worker(
        "z-refused",
        FakeCalls::answering(Ok(vec![RankReply {
            success: false,
            message: "busy".to_string(),
        }])),
    );
    let zmq_unsup = zmq_worker(
        "z-unsup",
        FakeCalls::answering(Err(CallFailure::Unsupported("no control".to_string()))),
    );
    let dead_http = worker("dead", "http://127.0.0.1:9", RuntimeType::Sglang);
    let mut bad_url = worker("bad-url", "http://bad-url:8000", RuntimeType::Sglang);
    bad_url.control_url = Some("http://[::1".to_string());

    let (hook, seen, _notify) = recording_hook();
    let st = state(
        vec![
            worker("ok", &ok_http.url, RuntimeType::Sglang),
            worker("e500", &err_500.url, RuntimeType::Sglang),
            worker("bfalse", &body_false.url, RuntimeType::Sglang),
            worker("park", &park_url, RuntimeType::Sglang),
            worker("s500", &stream_500_url, RuntimeType::Sglang),
            no_ctl,
            bad_client,
            keyed_plain,
            zmq_ok,
            zmq_refused,
            zmq_unsup,
            dead_http,
            bad_url,
        ],
        5,
    );
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, method, body, expected_status) in [
        (
            "/workers/missing/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::NOT_FOUND,
        ),
        (
            "/workers/ok/engine/a/b/c/d/e",
            Method::POST,
            "",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/workers/no-ctl/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/bad-cli/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/keyed/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/flush_cache",
            Method::GET,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/flush_cache",
            Method::POST,
            "[1,2]",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/workers/z-unsup/engine/flush_cache",
            Method::POST,
            "{}",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-refused/engine/flush_cache",
            Method::POST,
            "{}",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/workers/e500/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        (
            "/workers/bfalse/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::OK,
        ),
        (
            "/workers/dead/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::BAD_GATEWAY,
        ),
        (
            "/workers/bad-url/engine/flush_cache",
            Method::POST,
            "",
            StatusCode::BAD_GATEWAY,
        ),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), expected_status, "{uri}");
    }

    let s500_resp = app
        .clone()
        .oneshot(
            Request::post("/workers/s500/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(s500_resp.status(), StatusCode::BAD_GATEWAY);
    let s500_body = json_body(s500_resp).await;
    assert!(
        s500_body["message"]
            .as_str()
            .unwrap()
            .contains("reading response body"),
        "expected body-read failure after 500 header, got: {s500_body}"
    );

    for (uri, body) in [
        ("/workers/park/engine/pause_generation", "{}"),
        (
            "/workers/park/engine/update_weights_from_disk",
            r#"{"model_path":"/m","flush_cache":false}"#,
        ),
    ] {
        let mut fut = Box::pin(
            app.clone().oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            ),
        );
        tokio::select! {
            _ = &mut fut => panic!("parking request must stay pending for {uri}"),
            () = arrived.notified() => {}
        }
        drop(fut);
    }

    drain_runtime_tasks().await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "pre-dispatch rejections, refusals, connect errors, and non-flushing cancels must not flush: {:?}",
        *seen.lock().unwrap()
    );

    assert_eq!(
        app.clone()
            .oneshot(
                Request::post("/workers/ok/engine/flush_cache")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.oneshot(
            Request::post("/workers/z-ok/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
        .status(),
        StatusCode::OK
    );
    drain_runtime_tasks().await;
    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            vec![ok_http.url],
            vec!["ipc:///tmp/smg-zmq/z-ok".to_string()],
        ],
        "2xx HTTP and ZMQ flushes must each invoke the flush hook exactly once"
    );
}

#[tokio::test]
async fn single_worker_timeout_and_post_connect_errors_flush_cache() {
    use std::io::ErrorKind;

    use tokio::net::TcpListener;

    let (slow_url, _slow_arrived) = start_parking_http().await;
    let (body_err_url, _body_started) = start_truncated_chunked_http("200 OK", false).await;

    let drop_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let drop_addr = drop_listener.local_addr().unwrap();
    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    tokio::spawn(async move {
        if let Ok((stream, _)) = drop_listener.accept().await {
            let mut buf = [0u8; 256];
            loop {
                if stream.readable().await.is_err() {
                    break;
                }
                match stream.try_read(&mut buf) {
                    Ok(_) => break,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                    Err(_) => break,
                }
            }
            drop(stream);
        }
    });
    let drop_url = format!("http://{drop_addr}");

    let zmq_timeout = zmq_worker("z-to", FakeCalls::answering(Err(CallFailure::Timeout)));
    let zmq_failed = zmq_worker(
        "z-fail",
        FakeCalls::answering(Err(CallFailure::Failed("client closed".to_string()))),
    );
    let (hook, seen, _notify) = recording_hook();
    let st = state(
        vec![
            worker("slow", &slow_url, RuntimeType::Sglang),
            worker("body-err", &body_err_url, RuntimeType::Sglang),
            worker("drop-tcp", &drop_url, RuntimeType::Sglang),
            zmq_timeout,
            zmq_failed,
        ],
        1,
    );
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, expected_status, expected_url) in [
        (
            "/workers/slow/engine/flush_cache",
            StatusCode::GATEWAY_TIMEOUT,
            slow_url,
        ),
        (
            "/workers/body-err/engine/flush_cache",
            StatusCode::BAD_GATEWAY,
            body_err_url,
        ),
        (
            "/workers/drop-tcp/engine/flush_cache",
            StatusCode::BAD_GATEWAY,
            drop_url,
        ),
        (
            "/workers/z-to/engine/flush_cache",
            StatusCode::GATEWAY_TIMEOUT,
            "ipc:///tmp/smg-zmq/z-to".to_string(),
        ),
        (
            "/workers/z-fail/engine/flush_cache",
            StatusCode::BAD_GATEWAY,
            "ipc:///tmp/smg-zmq/z-fail".to_string(),
        ),
    ] {
        let before = seen.lock().unwrap().len();
        let resp = app
            .clone()
            .oneshot(Request::post(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), expected_status, "{uri}");
        if uri.contains("body-err") {
            let body = json_body(resp).await;
            assert!(
                body["message"]
                    .as_str()
                    .unwrap()
                    .contains("reading response body"),
                "expected 200 body-read failure, got: {body}"
            );
        }
        drain_runtime_tasks().await;
        let flushed = seen.lock().unwrap();
        assert_eq!(flushed.len(), before + 1, "{uri} must flush exactly once");
        assert_eq!(flushed[before], vec![expected_url], "{uri}");
    }
}

#[test]
fn single_worker_cancel_outside_runtime_and_after_worker_removal_still_flushes() {
    use std::sync::Mutex;

    use tokio::sync::Notify;

    struct MutableView(Mutex<Vec<RlWorkerInfo>>);
    impl crate::RlWorkerView for MutableView {
        fn list(&self) -> Vec<RlWorkerInfo> {
            self.0.lock().unwrap().clone()
        }
        fn get(&self, id: &str) -> Option<RlWorkerInfo> {
            self.0.lock().unwrap().iter().find(|w| w.id == id).cloned()
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let zmq_started = Arc::new(Notify::new());
    let mut zmq = worker("z-rm", "ipc:///tmp/smg-zmq/z-rm", RuntimeType::TokenSpeed);
    (zmq.connection_mode, zmq.control_url) = (ConnectionMode::Zmq, None);
    zmq.control_calls = Some(Arc::new(ParkControlCall {
        started: Arc::clone(&zmq_started),
    }));

    let view = Arc::new(MutableView(Mutex::new(vec![zmq.clone()])));
    let st = RlState::new(
        Arc::clone(&view) as Arc<dyn crate::RlWorkerView>,
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 2,
        },
    );
    let (hook, seen, notify) = recording_hook();
    st.set_cache_flush_hook(hook);

    let req = ProxyRequest::from_parts(
        Method::POST,
        "flush_cache",
        None,
        &HeaderMap::new(),
        Bytes::new(),
    )
    .unwrap();
    let mut fut = Box::pin(call_worker(&st, &zmq, &req));
    rt.block_on(async {
        tokio::select! {
            _ = &mut fut => panic!("parked ZMQ call must stay pending"),
            () = zmq_started.notified() => {}
        }
    });
    // Remove worker while call is in flight, then drop future outside the Tokio context.
    view.0.lock().unwrap().clear();
    drop(fut);
    rt.block_on(async {
        wait_for_flush_count(
            &seen,
            &notify,
            1,
            "single-worker cancel outside runtime after removal must still flush",
        )
        .await;
    });
    assert_eq!(seen.lock().unwrap()[0], vec!["ipc:///tmp/smg-zmq/z-rm"]);

    // Now that the worker is removed, a new pre-dispatch call must fail with 422 and not flush.
    rt.block_on(async {
        let err = call_worker(&st, &zmq, &req).await.unwrap_err();
        assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
        drain_runtime_tasks().await;
    });
    assert_eq!(
        seen.lock().unwrap().len(),
        1,
        "pre-dispatch rejection after worker removal must not flush"
    );
}

#[test]
fn flushes_cache_covers_release_sleep_and_reset_rules() {
    let cases = [
        (Method::POST, "release_memory_occupation", None, "", true),
        (Method::POST, "release_memory_occupation", None, "{}", true),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":null}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":[]}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["kv_cache"]}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"extra":{"nested":[1,2]},"tags":["weights","kv_cache"]}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["weights"],"tags":["kv_cache"]}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":123,"tags":["kv_cache"]}"#,
            true,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["weights"]}"#,
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["weights","cuda_graph"]}"#,
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["kv_cache"],"tags":["weights"]}"#,
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":"kv_cache"}"#,
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":123}"#,
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            "[1,2]",
            false,
        ),
        (
            Method::POST,
            "release_memory_occupation",
            None,
            r#"{"tags":["kv_cache"]} junk"#,
            false,
        ),
        (Method::GET, "release_memory_occupation", None, "", true),
        (
            Method::GET,
            "release_memory_occupation",
            None,
            r#"{"tags":["kv_cache"]}"#,
            true,
        ),
        (
            Method::GET,
            "release_memory_occupation",
            None,
            r#"{"tags":["weights"]}"#,
            false,
        ),
        (Method::POST, "sleep", None, "", true),
        (Method::POST, "sleep", Some("foo=bar"), "", true),
        (Method::POST, "sleep", Some("level=1"), "", true),
        (Method::POST, "sleep", Some("level=2"), "", true),
        (Method::POST, "sleep", Some("level=%31"), "", true),
        (Method::POST, "sleep", Some("level=+1"), "", true),
        (Method::POST, "sleep", Some("level=%2B2"), "", true),
        (Method::POST, "sleep", Some("level=01"), "", true),
        (Method::POST, "sleep", Some("level=0&level=2"), "", true),
        (Method::POST, "sleep", Some("%6Cevel=1"), "", true),
        (Method::POST, "sleep", Some("level=0"), "", false),
        (Method::POST, "sleep", Some("level=3"), "", false),
        (Method::POST, "sleep", Some("level=-1"), "", false),
        (Method::POST, "sleep", Some("level="), "", false),
        (Method::POST, "sleep", Some("level"), "", false),
        (Method::POST, "sleep", Some("level=abc"), "", false),
        (Method::POST, "sleep", Some("level=1.0"), "", false),
        (Method::POST, "sleep", Some("level=1&level=0"), "", false),
        (Method::POST, "sleep", Some("%6Cevel=0"), "", false),
        (Method::GET, "sleep", Some("level=1"), "", false),
        (Method::POST, "reset_prefix_cache", None, "", true),
        (
            Method::POST,
            "reset_prefix_cache",
            Some("reset_running_requests=true&reset_connector=true"),
            "",
            true,
        ),
        (Method::GET, "reset_prefix_cache", None, "", false),
        (Method::POST, "reset_prefix_cache/extra", None, "", false),
        (Method::POST, "resume_memory_occupation", None, "{}", false),
        (Method::POST, "wake_up", None, "", false),
        (Method::GET, "flush_cache", None, "", true),
    ];
    for (method, path, query, body, want) in cases {
        let req = ProxyRequest::from_parts(
            method.clone(),
            path,
            query,
            &HeaderMap::new(),
            Bytes::from_static(body.as_bytes()),
        )
        .unwrap();
        assert_eq!(
            flushes_cache(&req),
            want,
            "{method} /{path}?{query:?} body={body}"
        );
    }
}

#[tokio::test]
async fn lifecycle_routes_flush_across_http_grpc_and_zmq_and_skip_refusals_and_pre_dispatch() {
    let ok_http = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let err_500 = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({"e": 1}), 0).await;
    let body_false = FakeEngine::start(StatusCode::OK, json!({"success": false}), 0).await;

    let mut g0 = worker("g0", "grpc://g:30000@0", RuntimeType::Vllm);
    (g0.connection_mode, g0.control_url) = (ConnectionMode::Grpc, Some(ok_http.url.clone()));
    let mut g1 = worker("g1", "grpc://g:30000@1", RuntimeType::Vllm);
    (g1.connection_mode, g1.control_url) = (ConnectionMode::Grpc, Some(ok_http.url.clone()));
    let mut g_no_ctl = worker("g-no-ctl", "grpc://no-ctl:30000", RuntimeType::Vllm);
    (g_no_ctl.connection_mode, g_no_ctl.control_url) = (ConnectionMode::Grpc, None);

    let z_ok_calls = FakeCalls::succeeding(1);
    let zmq_ok = zmq_worker("z-ok", z_ok_calls.clone());
    let zmq_refused = zmq_worker(
        "z-refused",
        FakeCalls::answering(Ok(vec![
            RankReply {
                success: false,
                message: "rank 0 busy".to_string(),
            },
            RankReply {
                success: false,
                message: "rank 1 busy".to_string(),
            },
        ])),
    );
    let z_mix_calls = FakeCalls::answering(Ok(vec![
        RankReply {
            success: true,
            message: String::new(),
        },
        RankReply {
            success: false,
            message: "rank 1 busy".to_string(),
        },
    ]));
    let mut zmq_mix_0 = worker(
        "z-mix-0",
        "ipc:///tmp/smg-zmq/z-mix@0",
        RuntimeType::TokenSpeed,
    );
    (zmq_mix_0.connection_mode, zmq_mix_0.control_url) = (ConnectionMode::Zmq, None);
    zmq_mix_0.control_calls = Some(z_mix_calls.clone());
    let mut zmq_mix_1 = worker(
        "z-mix-1",
        "ipc:///tmp/smg-zmq/z-mix@1",
        RuntimeType::TokenSpeed,
    );
    (zmq_mix_1.connection_mode, zmq_mix_1.control_url) = (ConnectionMode::Zmq, None);
    zmq_mix_1.control_calls = Some(z_mix_calls);
    let zmq_unsup = zmq_worker(
        "z-unsup",
        FakeCalls::answering(Err(CallFailure::Unsupported("no control".to_string()))),
    );
    let dead_http = worker("dead", "http://127.0.0.1:9", RuntimeType::Vllm);

    let (hook, seen, _notify) = recording_hook();
    let st = state(
        vec![
            worker("h-ok", &ok_http.url, RuntimeType::Vllm),
            worker("h-500", &err_500.url, RuntimeType::Sglang),
            worker("h-false", &body_false.url, RuntimeType::Sglang),
            g0,
            g1,
            g_no_ctl,
            zmq_ok,
            zmq_refused,
            zmq_mix_0,
            zmq_mix_1,
            zmq_unsup,
            dead_http,
        ],
        5,
    );
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, method, body, expected_status) in [
        (
            "/workers/missing/engine/reset_prefix_cache",
            Method::POST,
            "",
            StatusCode::NOT_FOUND,
        ),
        (
            "/workers/g-no-ctl/engine/sleep?level=1",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/release_memory_occupation",
            Method::GET,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/sleep?level=0",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/sleep?level=2",
            Method::POST,
            "",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/z-ok/engine/release_memory_occupation",
            Method::POST,
            "[1,2]",
            StatusCode::BAD_REQUEST,
        ),
        (
            "/workers/z-refused/engine/release_memory_occupation",
            Method::POST,
            r#"{"tags":["kv_cache"]}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            "/workers/z-unsup/engine/release_memory_occupation",
            Method::POST,
            "{}",
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/workers/h-500/engine/release_memory_occupation",
            Method::POST,
            "{}",
            StatusCode::INTERNAL_SERVER_ERROR,
        ),
        (
            "/workers/h-false/engine/release_memory_occupation",
            Method::POST,
            r#"{"tags":["kv_cache"]}"#,
            StatusCode::OK,
        ),
        (
            "/workers/dead/engine/sleep?level=2",
            Method::POST,
            "",
            StatusCode::BAD_GATEWAY,
        ),
        (
            "/workers/h-ok/engine/release_memory_occupation",
            Method::POST,
            r#"{"tags":["weights"]}"#,
            StatusCode::OK,
        ),
        (
            "/workers/h-ok/engine/release_memory_occupation",
            Method::GET,
            r#"{"tags":["weights"]}"#,
            StatusCode::OK,
        ),
        (
            "/workers/h-ok/engine/sleep?level=0",
            Method::POST,
            "",
            StatusCode::OK,
        ),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), expected_status, "{uri}");
    }
    drain_runtime_tasks().await;
    assert!(
        z_ok_calls.seen().is_empty(),
        "rejected ZMQ GET, invalid body, and sleep?level=* must not dispatch: {:?}",
        z_ok_calls.seen()
    );
    assert!(
        seen.lock().unwrap().is_empty(),
        "refusals, pre-dispatch errors, weights-only release, and sleep level=0 must not flush: {:?}",
        *seen.lock().unwrap()
    );

    for (method, uri, body, expected_status, want_urls) in [
        (
            Method::POST,
            "/workers/h-ok/engine/sleep?level=1",
            "",
            StatusCode::OK,
            vec![ok_http.url.clone()],
        ),
        (
            Method::POST,
            "/workers/h-ok/engine/reset_prefix_cache",
            "",
            StatusCode::OK,
            vec![ok_http.url.clone()],
        ),
        (
            Method::GET,
            "/workers/h-ok/engine/release_memory_occupation",
            r#"{"tags":["kv_cache"]}"#,
            StatusCode::OK,
            vec![ok_http.url.clone()],
        ),
        (
            Method::POST,
            "/workers/g0/engine/release_memory_occupation",
            r#"{"tags":["kv_cache"]}"#,
            StatusCode::OK,
            vec![
                "grpc://g:30000@0".to_string(),
                "grpc://g:30000@1".to_string(),
            ],
        ),
        (
            Method::POST,
            "/workers/z-ok/engine/release_memory_occupation",
            "",
            StatusCode::OK,
            vec!["ipc:///tmp/smg-zmq/z-ok".to_string()],
        ),
        (
            Method::POST,
            "/workers/z-ok/engine/sleep",
            "",
            StatusCode::OK,
            vec!["ipc:///tmp/smg-zmq/z-ok".to_string()],
        ),
        (
            Method::POST,
            "/workers/z-mix-0/engine/release_memory_occupation",
            r#"{"tags":["kv_cache"]}"#,
            StatusCode::BAD_REQUEST,
            vec![
                "ipc:///tmp/smg-zmq/z-mix@0".to_string(),
                "ipc:///tmp/smg-zmq/z-mix@1".to_string(),
            ],
        ),
    ] {
        let before = seen.lock().unwrap().len();
        let req = Request::builder()
            .method(method.clone())
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), expected_status, "{method} {uri}");
        if expected_status == StatusCode::BAD_REQUEST {
            let payload = json_body(resp).await;
            assert_eq!(payload["status"], 400);
            assert_eq!(payload["body"]["success"], false);
            assert_eq!(payload["body"]["message"], "rank 1 busy");
        }
        drain_runtime_tasks().await;
        let batches = seen.lock().unwrap();
        assert_eq!(batches.len(), before + 1, "{method} {uri} must flush once");
        assert_eq!(batches[before], want_urls, "{method} {uri}");
    }
    let dispatched: Vec<(String, Option<Value>)> = z_ok_calls
        .seen()
        .into_iter()
        .map(|(m, b, _)| (m, b))
        .collect();
    assert_eq!(
        dispatched,
        vec![
            ("release_memory_occupation".to_string(), None),
            ("sleep".to_string(), None),
        ]
    );
}

#[tokio::test]
async fn lifecycle_routes_inflight_cancel_flushes_matching_and_skips_non_flushing() {
    use tokio::sync::Notify;

    let (park_url, arrived) = start_parking_http().await;
    let zmq_started = Arc::new(Notify::new());
    let mut zmq = worker(
        "z-park",
        "ipc:///tmp/smg-zmq/z-park",
        RuntimeType::TokenSpeed,
    );
    (zmq.connection_mode, zmq.control_url) = (ConnectionMode::Zmq, None);
    zmq.control_calls = Some(Arc::new(ParkControlCall {
        started: Arc::clone(&zmq_started),
    }));
    let mut grpc = worker("g-park", "grpc://g-park:30000", RuntimeType::Sglang);
    (grpc.connection_mode, grpc.control_url) = (ConnectionMode::Grpc, Some(park_url.clone()));

    let (hook, seen, notify) = recording_hook();
    let st = state(
        vec![worker("h-park", &park_url, RuntimeType::Vllm), grpc, zmq],
        5,
    );
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, body) in [
        (
            "/workers/h-park/engine/release_memory_occupation",
            r#"{"tags":["weights"]}"#,
        ),
        ("/workers/h-park/engine/sleep?level=0", ""),
    ] {
        let mut fut = Box::pin(
            app.clone().oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            ),
        );
        tokio::select! {
            _ = &mut fut => panic!("parking request must stay pending for {uri}"),
            () = arrived.notified() => {}
        }
        drop(fut);
    }
    drain_runtime_tasks().await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "cancelled non-flushing lifecycle calls must not flush: {:?}",
        *seen.lock().unwrap()
    );

    for (idx, (uri, body, want_url, is_zmq)) in [
        (
            "/workers/h-park/engine/sleep?level=2",
            "",
            park_url.clone(),
            false,
        ),
        (
            "/workers/h-park/engine/reset_prefix_cache",
            "",
            park_url,
            false,
        ),
        (
            "/workers/g-park/engine/release_memory_occupation",
            "{}",
            "grpc://g-park:30000".to_string(),
            false,
        ),
        (
            "/workers/z-park/engine/release_memory_occupation",
            r#"{"tags":["kv_cache"]}"#,
            "ipc:///tmp/smg-zmq/z-park".to_string(),
            true,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut fut = Box::pin(
            app.clone().oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            ),
        );
        let gate = if is_zmq { &zmq_started } else { &arrived };
        tokio::select! {
            _ = &mut fut => panic!("parking request must stay pending for {uri}"),
            () = gate.notified() => {}
        }
        drop(fut);
        wait_for_flush_count(
            &seen,
            &notify,
            idx + 1,
            "cancelled in-flight lifecycle call must schedule cache cleanup",
        )
        .await;
        assert_eq!(seen.lock().unwrap()[idx], vec![want_url], "{uri}");
    }
}
