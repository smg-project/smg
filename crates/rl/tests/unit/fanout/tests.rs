use std::sync::Arc;

use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use openai_protocol::worker::{ConnectionMode, RuntimeType};
use serde_json::{json, Value};
use tower::ServiceExt;

use super::*;
use crate::{
    config::RlConfig,
    router,
    testing::{worker, FakeEngine, FakeView},
};

fn state(workers: Vec<RlWorkerInfo>, concurrency: usize) -> Arc<RlState> {
    let cfg = RlConfig {
        enabled: true,
        control_timeout_secs: 5,
        fanout_concurrency: concurrency,
    };
    Arc::new(RlState::new(Arc::new(FakeView(workers)), cfg))
}

async fn json_body(resp: Response) -> Value {
    serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

#[tokio::test]
async fn all_success_is_200_and_each_engine_called_once() {
    let e1 = FakeEngine::start(StatusCode::OK, json!({"ok": 1}), 0).await;
    let e2 = FakeEngine::start(StatusCode::OK, json!({"ok": 2}), 0).await;
    let app = router::<()>(state(
        vec![
            worker("w1", &e1.url, RuntimeType::Sglang),
            worker("w2", &e2.url, RuntimeType::Sglang),
            worker("v1", &format!("{}/v", e2.url), RuntimeType::Vllm),
        ],
        8,
    ));
    let req = Request::post("/engine/pause_generation?selector=engine%3Dsglang")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"mode":"abort"}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["total"], 2);
    assert_eq!(body["succeeded"], 2);
    assert_eq!(body["failed"].as_array().unwrap().len(), 0);
    assert_eq!(body["results"]["w1"]["body"]["ok"], 1);
    assert_eq!(body["results"]["w2"]["status"], 200);
    assert_eq!(e1.seen().len(), 1);
    assert_eq!(
        e2.seen().len(),
        1,
        "vllm worker sharing e2 was not selected"
    );
    assert_eq!(&e1.seen()[0].body[..], br#"{"mode":"abort"}"#);
    assert_eq!(
        e1.seen()[0].query,
        None,
        "selector stripped from engine query"
    );
}

#[tokio::test]
async fn one_failure_is_207_and_names_the_worker() {
    let good = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let bad = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({"e": 1}), 0).await;
    let mut grpc = worker("g1", &format!("{}/grpc", good.url), RuntimeType::Sglang);
    grpc.connection_mode = ConnectionMode::Grpc;
    grpc.control_url = None;
    let app = router::<()>(state(
        vec![
            worker("w1", &good.url, RuntimeType::Sglang),
            worker("w2", &bad.url, RuntimeType::Sglang),
            worker("w3", "http://127.0.0.1:9", RuntimeType::Sglang),
            grpc,
        ],
        8,
    ));
    let req = Request::post("/engine/flush_cache?selector=engine%3Dsglang")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::MULTI_STATUS);
    let body = json_body(resp).await;
    assert_eq!(body["total"], 4);
    assert_eq!(body["succeeded"], 1);
    let failed: Vec<&str> = body["failed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["worker_id"].as_str().unwrap())
        .collect();
    assert_eq!(failed, ["g1", "w2", "w3"]);
    let by_id = |id: &str| {
        body["failed"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["worker_id"] == id)
            .cloned()
            .unwrap()
    };
    assert_eq!(by_id("w2")["error"], "upstream_error");
    assert_eq!(by_id("w2")["status"], 500);
    assert_eq!(by_id("w3")["error"], "upstream_unreachable");
    assert_eq!(by_id("g1")["error"], "no_control_endpoint");
    assert_eq!(by_id("g1")["connection_mode"], "grpc");
    assert_eq!(
        body["results"]["w2"]["status"], 500,
        "failed also in results"
    );
    assert!(
        body["results"].get("w3").is_none(),
        "no outcome for transport failure"
    );
}

#[tokio::test]
async fn selector_errors_are_400() {
    let e = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let app = router::<()>(state(vec![worker("w1", &e.url, RuntimeType::Sglang)], 8));

    let r = app
        .clone()
        .oneshot(Request::post("/engine/pause").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(r).await["error"], "selector_required");

    let r = app
        .clone()
        .oneshot(
            Request::post("/engine/pause?selector=")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(json_body(r).await["error"], "selector_required");

    let r = app
        .clone()
        .oneshot(
            Request::post("/engine/pause?selector=engine%3D%3D")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    assert_eq!(json_body(r).await["error"], "invalid_selector");

    let r = app
        .oneshot(
            Request::post("/engine/pause?selector=engine%3Dtrtllm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    let b = json_body(r).await;
    assert_eq!(b["error"], "no_workers_match");
    assert_eq!(b["selector"], "engine=trtllm");
    assert!(e.seen().is_empty());
}

#[tokio::test]
async fn dp_ranks_collapse_to_one_call_and_url_selector_targets_one() {
    let e = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let app = router::<()>(state(
        vec![
            worker("r0", &format!("{}@0", e.url), RuntimeType::Sglang),
            worker("r1", &format!("{}@1", e.url), RuntimeType::Sglang),
            worker("r2", &format!("{}@2", e.url), RuntimeType::Sglang),
        ],
        8,
    ));
    let sel = format!("url={}@0", e.url);
    let uri = format!("/engine/pause?selector={}", urlenc(&sel));
    let r = app
        .oneshot(Request::post(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(json_body(r).await["total"], 1);
    assert_eq!(e.seen().len(), 1);
}

#[tokio::test]
async fn cache_flush_hook_uses_keyed_dp_lookup_defaults_update_weights_and_skips_body_false() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };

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

    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook: crate::CacheFlushHook = {
        let seen = Arc::clone(&seen);
        Arc::new(move |mut urls: Vec<String>| {
            let seen = Arc::clone(&seen);
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                Ok(())
            })
        })
    };

    let ok = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let body_false = FakeEngine::start(StatusCode::OK, json!({"success": false}), 0).await;
    let list_calls = Arc::new(AtomicUsize::new(0));
    let workers = vec![
        worker("r0", &format!("{}@0", ok.url), RuntimeType::Sglang),
        worker("r1", &format!("{}@1", ok.url), RuntimeType::Sglang),
        worker("f1", &body_false.url, RuntimeType::Vllm),
    ];
    let view = Arc::new(CountingView {
        workers,
        list_calls: Arc::clone(&list_calls),
    });
    let st = Arc::new(RlState::new(
        view,
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 4,
        },
    ));
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    let req = Request::post("/workers/r0/engine/flush_cache")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(req).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        list_calls.load(Ordering::Relaxed),
        0,
        "targeted DP flush must not scan the fleet via view.list()"
    );
    assert_eq!(
        *seen.lock().unwrap(),
        vec![vec![format!("{}@0", ok.url), format!("{}@1", ok.url)]]
    );

    let req = Request::post("/workers/r0/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(
            r#"{"model_path":"/ckpt","weight_version":"42"}"#,
        ))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(req).await.unwrap().status(),
        StatusCode::OK
    );
    let both_ranks = vec![format!("{}@0", ok.url), format!("{}@1", ok.url)];
    assert_eq!(
        seen.lock().unwrap().get(1).cloned(),
        Some(both_ranks.clone()),
        "omitted flush_cache must flush all DP sibling ranks"
    );

    let get_req = Request::get("/engine/flush_cache?selector=engine%3Dsglang")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(get_req).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().get(2).cloned(),
        Some(both_ranks.clone()),
        "GET fan-out flush_cache must flush both DP sibling ranks"
    );

    let post_req = Request::post("/workers/f1/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"flush_cache":true}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(post_req).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().len(),
        3,
        "200 with success:false must not clear cache"
    );

    let dup_true = Request::post("/workers/r0/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"flush_cache":false,"flush_cache":true}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(dup_true).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().get(3).cloned(),
        Some(both_ranks.clone()),
        "last duplicate flush_cache:true must clear both DP ranks"
    );

    let dup_mixed = Request::post("/workers/r0/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"flush_cache":0,"flush_cache":true}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(dup_mixed).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().get(4).cloned(),
        Some(both_ranks.clone()),
        "last duplicate flush_cache:true after non-bool must clear both DP ranks"
    );

    let lax_one = Request::post("/workers/r0/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"flush_cache":1}"#))
        .unwrap();
    assert_eq!(
        app.clone().oneshot(lax_one).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().get(5).cloned(),
        Some(both_ranks),
        "non-false flush_cache:1 must clear both DP ranks"
    );

    let dup_false = Request::post("/workers/r0/engine/update_weights_from_disk")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"flush_cache":true,"flush_cache":false}"#))
        .unwrap();
    assert_eq!(
        app.oneshot(dup_false).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(
        seen.lock().unwrap().len(),
        6,
        "last duplicate flush_cache:false must not clear cache"
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mixed_ct_url = format!("http://{}", listener.local_addr().unwrap());
    let mixed_app = axum::Router::new()
        .route(
            "/update_weights_from_disk",
            axum::routing::post(|| async {
                (
                    StatusCode::OK,
                    [(http::header::CONTENT_TYPE, "Application/JSON")],
                    r#"{"success":false}"#,
                )
            }),
        )
        .route(
            "/update_weights_from_distributed",
            axum::routing::post(|| async {
                (
                    StatusCode::OK,
                    [(
                        http::header::CONTENT_TYPE,
                        "Application/Problem+JSON; charset=utf-8",
                    )],
                    r#"{"success":false}"#,
                )
            }),
        );
    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    tokio::spawn(async move {
        let _ = axum::serve(listener, mixed_app).await;
    });
    let mixed_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let mixed_hook: crate::CacheFlushHook = {
        let mixed_seen = Arc::clone(&mixed_seen);
        Arc::new(move |urls| {
            let mixed_seen = Arc::clone(&mixed_seen);
            Box::pin(async move {
                mixed_seen.lock().unwrap().push(urls);
                Ok(())
            })
        })
    };
    let mixed_st = Arc::new(RlState::new(
        Arc::new(FakeView(vec![worker(
            "m1",
            &mixed_ct_url,
            RuntimeType::Sglang,
        )])),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 2,
        },
    ));
    mixed_st.set_cache_flush_hook(mixed_hook);
    let mixed_router = router::<()>(mixed_st);
    for (uri, ct) in [
        (
            "/workers/m1/engine/update_weights_from_disk",
            "Application/JSON",
        ),
        (
            "/engine/update_weights_from_disk?selector=engine%3Dsglang",
            "Application/JSON",
        ),
        (
            "/workers/m1/engine/update_weights_from_distributed",
            "Application/Problem+JSON; charset=utf-8",
        ),
        (
            "/engine/update_weights_from_distributed?selector=engine%3Dsglang",
            "Application/Problem+JSON; charset=utf-8",
        ),
    ] {
        let r = Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from(r#"{"flush_cache":true}"#))
            .unwrap();
        assert_eq!(
            mixed_router.clone().oneshot(r).await.unwrap().status(),
            StatusCode::OK
        );
        assert!(
            mixed_seen.lock().unwrap().is_empty(),
            "{ct} 200 with success:false on {uri} must not invoke flush hook"
        );
    }
}

#[test]
fn cache_flush_warning_omits_url_credentials_and_drop_cleans_across_runtimes() {
    use std::{fmt, future::pending, sync::Mutex, time::Duration};

    use async_trait::async_trait;
    use tokio::sync::Notify;
    use tracing::{
        field::{Field, Visit},
        span::{Attributes, Id, Record},
        Event, Metadata, Subscriber,
    };

    use crate::calls::{CallFailure, RankReply, RlControlCalls};

    struct Capture(Arc<Mutex<Vec<String>>>);
    struct Msg(String);
    impl Visit for Msg {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            self.0.push_str(&format!(" {}={value:?}", field.name()));
        }
    }
    impl Subscriber for Capture {
        fn enabled(&self, meta: &Metadata<'_>) -> bool {
            *meta.level() <= tracing::Level::WARN
        }
        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut m = Msg(String::new());
            event.record(&mut m);
            self.0.lock().unwrap().push(m.0);
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    #[derive(Debug)]
    struct ParkCall(Arc<Notify>);
    #[async_trait]
    impl RlControlCalls for ParkCall {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            self.0.notify_one();
            pending().await
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let logs = Arc::new(Mutex::new(Vec::new()));
    let ok_url = rt.block_on(async { FakeEngine::start(StatusCode::OK, json!({}), 0).await.url });

    let mut cred = worker(
        "w-secret",
        "http://user:oksecret@127.0.0.1:9?token=qok",
        RuntimeType::Sglang,
    );
    cred.control_url = Some(ok_url.clone());
    let fail_st = Arc::new(RlState::new(
        Arc::new(FakeView(vec![cred])),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 1,
        },
    ));
    fail_st.set_cache_flush_hook(Arc::new(|_| {
        Box::pin(async { Err("controller unavailable".to_owned()) })
    }));
    static BESIDE: std::sync::OnceLock<tracing::Dispatch> = std::sync::OnceLock::new();
    BESIDE.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));
    tracing::subscriber::with_default(Capture(Arc::clone(&logs)), || {
        rt.block_on(async {
            let resp = router::<()>(fail_st)
                .oneshot(
                    Request::post("/workers/w-secret/engine/flush_cache")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        });
    });
    let joined = logs.lock().unwrap().join("\n");
    assert!(
        joined.contains("w-secret"),
        "cleanup warning must name the worker id, got: {joined}"
    );
    assert!(
        !joined.contains("oksecret") && !joined.contains("qok"),
        "cleanup warning must not leak URL credentials or query tokens, got: {joined}"
    );

    let (seen, notify) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Notify::new()));
    let slow_started = Arc::new(Notify::new());
    let mut slow = worker("slow", "zmq://slow:1", RuntimeType::TokenSpeed);
    (slow.connection_mode, slow.control_url) = (ConnectionMode::Zmq, None);
    slow.control_calls = Some(Arc::new(ParkCall(Arc::clone(&slow_started))));
    let targets = vec![worker("fast", &ok_url, RuntimeType::Sglang), slow];
    let st = RlState::new(
        Arc::new(FakeView(targets.clone())),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 1,
        },
    );
    let hook: crate::CacheFlushHook = {
        let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
        Arc::new(move |mut urls: Vec<String>| {
            let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                notify.notify_waiters();
                Ok(())
            })
        })
    };
    st.set_cache_flush_hook(hook);
    let req = ProxyRequest::from_parts(
        Method::POST,
        "flush_cache",
        None,
        &HeaderMap::new(),
        Bytes::new(),
    )
    .unwrap();
    let mut fut = Box::pin(run_fanout(&st, targets, &req));
    rt.block_on(async {
        tokio::select! {
            _ = &mut fut => panic!("slow target must stay parked"),
            () = slow_started.notified() => {}
        }
    });
    // Drop outside the Tokio runtime context while `rt` is still alive.
    drop(fut);
    rt.block_on(async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while seen.lock().unwrap().is_empty() {
            let notified = notify.notified();
            if !seen.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::timeout_at(deadline, notified).await.expect(
                "drop outside tokio context must still schedule cleanup via captured handle",
            );
        }
    });
    let mut expected = vec![ok_url.clone(), "zmq://slow:1".to_string()];
    expected.sort();
    assert_eq!(seen.lock().unwrap()[0], expected);

    // Dropping inside a second live runtime while the first is idle must run on the live one.
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let slow2_started = Arc::new(Notify::new());
    let mut slow2 = worker("slow2", "zmq://slow2:1", RuntimeType::TokenSpeed);
    (slow2.connection_mode, slow2.control_url) = (ConnectionMode::Zmq, None);
    slow2.control_calls = Some(Arc::new(ParkCall(Arc::clone(&slow2_started))));
    let targets2 = vec![worker("fast2", &ok_url, RuntimeType::Sglang), slow2];
    let st2 = RlState::new(
        Arc::new(FakeView(targets2.clone())),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 1,
        },
    );
    let (seen2, notify2) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Notify::new()));
    let hook2: crate::CacheFlushHook = {
        let (seen2, notify2) = (Arc::clone(&seen2), Arc::clone(&notify2));
        Arc::new(move |mut urls: Vec<String>| {
            let (seen2, notify2) = (Arc::clone(&seen2), Arc::clone(&notify2));
            Box::pin(async move {
                urls.sort();
                seen2.lock().unwrap().push(urls);
                notify2.notify_waiters();
                Ok(())
            })
        })
    };
    st2.set_cache_flush_hook(hook2);
    let mut fut2 = Box::pin(run_fanout(&st2, targets2, &req));
    rt.block_on(async {
        tokio::select! {
            _ = &mut fut2 => panic!("slow2 must stay parked"),
            () = slow2_started.notified() => {}
        }
    });
    rt2.block_on(async {
        drop(fut2);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while seen2.lock().unwrap().is_empty() {
            let notified = notify2.notified();
            if !seen2.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::timeout_at(deadline, notified)
                .await
                .expect("drop inside another active runtime must schedule on current runtime");
        }
    });
    let mut expected2 = vec![ok_url, "zmq://slow2:1".to_string()];
    expected2.sort();
    assert_eq!(seen2.lock().unwrap()[0], expected2);
}

#[tokio::test]
async fn cache_flush_hook_fires_for_completed_workers_when_fanout_is_cancelled() {
    use std::{future::pending, sync::Mutex, time::Duration};

    use async_trait::async_trait;
    use tokio::sync::Notify;

    use crate::calls::{CallFailure, RankReply, RlControlCalls};

    #[derive(Debug)]
    struct ParkCall(Arc<Notify>);
    #[async_trait]
    impl RlControlCalls for ParkCall {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            self.0.notify_one();
            pending().await
        }
    }

    let ok = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let (seen, notify) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Notify::new()));
    let hook: crate::CacheFlushHook = {
        let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
        Arc::new(move |mut urls: Vec<String>| {
            let (seen, notify) = (Arc::clone(&seen), Arc::clone(&notify));
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                notify.notify_waiters();
                Ok(())
            })
        })
    };
    let slow_started = Arc::new(Notify::new());
    let mut slow = worker("slow", "zmq://slow:1", RuntimeType::TokenSpeed);
    (slow.connection_mode, slow.control_url) = (ConnectionMode::Zmq, None);
    slow.control_calls = Some(Arc::new(ParkCall(Arc::clone(&slow_started))));
    let targets = vec![worker("fast", &ok.url, RuntimeType::Sglang), slow];
    let st = RlState::new(
        Arc::new(FakeView(targets.clone())),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 1,
        },
    );
    st.set_cache_flush_hook(hook);
    let req = ProxyRequest::from_parts(
        Method::POST,
        "flush_cache",
        None,
        &HeaderMap::new(),
        Bytes::new(),
    )
    .unwrap();
    let mut fut = Box::pin(run_fanout(&st, targets, &req));
    tokio::select! {
        _ = &mut fut => panic!("slow target must stay parked"),
        () = slow_started.notified() => {}
    }
    drop(fut);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while seen.lock().unwrap().is_empty() {
        let notified = notify.notified();
        if !seen.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::timeout_at(deadline, notified)
            .await
            .expect("drop hook must fire for already-flushed worker");
    }
    let mut expected = vec![ok.url.clone(), "zmq://slow:1".to_string()];
    expected.sort();
    assert_eq!(seen.lock().unwrap()[0], expected);

    let panic_st = Arc::new(RlState::new(
        Arc::new(FakeView(vec![worker("w1", &ok.url, RuntimeType::Sglang)])),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 1,
        },
    ));
    panic_st.set_cache_flush_hook(Arc::new(|_| {
        Box::pin(async move { panic!("simulated hook panic") })
    }));
    let resp = router::<()>(panic_st)
        .oneshot(
            Request::post("/workers/w1/engine/flush_cache")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "a panicking flush hook must not fail an RL call the engine carried out"
    );
}

#[tokio::test]
async fn concurrency_is_capped() {
    let e = FakeEngine::start(StatusCode::OK, json!({}), 150).await;
    let workers: Vec<RlWorkerInfo> = (0..6)
        .map(|i| {
            worker(
                &format!("w{i}"),
                &format!("{}/{i}", e.url),
                RuntimeType::Sglang,
            )
        })
        .collect();
    // base_url differs per worker (path suffix) so they are 6 targets on one engine.
    let app = router::<()>(state(workers, 2));
    let r = app
        .oneshot(
            Request::post("/engine/pause?selector=engine%3Dsglang")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(e.seen().len(), 6);
    assert!(e.peak_concurrency() <= 2, "peak {}", e.peak_concurrency());
}

fn urlenc(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

#[tokio::test]
async fn a_fanout_reaches_workers_over_their_engine_connection() {
    use crate::testing::{zmq_worker, FakeCalls};

    let (a, b) = (FakeCalls::succeeding(2), FakeCalls::succeeding(1));
    let app = router::<()>(state(
        vec![zmq_worker("z1", a.clone()), zmq_worker("z2", b.clone())],
        8,
    ));
    let req = Request::post("/engine/release_memory_occupation?selector=engine%3Dtokenspeed")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"tags":["kv_cache"]}"#))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = json_body(resp).await;
    assert_eq!(body["succeeded"], 2);
    for calls in [a, b] {
        let seen = calls.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, "release_memory_occupation");
        assert_eq!(seen[0].1, Some(json!({"tags": ["kv_cache"]})));
    }
}

#[tokio::test]
async fn fanout_partial_cancel_flushes_completed_and_inflight_not_queued_or_refused() {
    use std::{future::pending, sync::Mutex, time::Duration};

    use async_trait::async_trait;
    use axum::routing::any;
    use tokio::{
        net::TcpListener,
        sync::Notify,
        time::{timeout_at, Instant as TokioInstant},
    };

    use crate::calls::{CallFailure, RankReply, RlControlCalls};

    #[derive(Debug)]
    struct ParkCall(Arc<Notify>);
    #[async_trait]
    impl RlControlCalls for ParkCall {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            self.0.notify_one();
            pending().await
        }
    }

    let ok = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let err_500 = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({}), 0).await;
    let unstarted = FakeEngine::start(StatusCode::OK, json!({}), 0).await;

    let http_arrived = Arc::new(Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let park_addr = listener.local_addr().unwrap();
    let park_app = axum::Router::new().route(
        "/{*path}",
        any({
            let http_arrived = Arc::clone(&http_arrived);
            move || {
                let http_arrived = Arc::clone(&http_arrived);
                async move {
                    http_arrived.notify_one();
                    pending::<StatusCode>().await
                }
            }
        }),
    );
    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    tokio::spawn(async move {
        let _ = axum::serve(listener, park_app).await;
    });
    let park_http_url = format!("http://{park_addr}");

    let zmq_arrived = Arc::new(Notify::new());
    let mut inflight_zmq = worker("in-zmq", "zmq://in-zmq:1", RuntimeType::TokenSpeed);
    (inflight_zmq.connection_mode, inflight_zmq.control_url) = (ConnectionMode::Zmq, None);
    inflight_zmq.control_calls = Some(Arc::new(ParkCall(Arc::clone(&zmq_arrived))));

    let mut no_ctl = worker("no-ctl", "grpc://no-ctl:30000", RuntimeType::Sglang);
    (no_ctl.connection_mode, no_ctl.control_url) = (ConnectionMode::Grpc, None);

    let targets = vec![
        worker("refused", &err_500.url, RuntimeType::Sglang),
        no_ctl,
        worker("done", &ok.url, RuntimeType::Sglang),
        worker("in-http", &park_http_url, RuntimeType::Sglang),
        inflight_zmq,
        worker("queued", &unstarted.url, RuntimeType::Sglang),
    ];
    let st = RlState::new(
        Arc::new(FakeView(targets.clone())),
        RlConfig {
            enabled: true,
            control_timeout_secs: 5,
            fanout_concurrency: 2,
        },
    );
    let (seen, notify) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Notify::new()));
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
    st.set_cache_flush_hook(hook);

    let req = ProxyRequest::from_parts(
        Method::POST,
        "flush_cache",
        None,
        &HeaderMap::new(),
        Bytes::new(),
    )
    .unwrap();
    let mut fut = Box::pin(run_fanout(&st, targets, &req));
    tokio::select! {
        _ = &mut fut => panic!("in-flight targets must stay parked"),
        () = async {
            tokio::join!(http_arrived.notified(), zmq_arrived.notified());
        } => {}
    }
    drop(fut);
    let deadline = TokioInstant::now() + Duration::from_secs(5);
    while seen.lock().unwrap().is_empty() {
        let notified = notify.notified();
        if !seen.lock().unwrap().is_empty() {
            break;
        }
        timeout_at(deadline, notified)
            .await
            .expect("cancelled fan-out must flush completed and in-flight targets");
    }
    #[expect(clippy::disallowed_methods, reason = "test barrier for spawned flush")]
    tokio::spawn(async {}).await.unwrap();

    let mut expected = vec![ok.url, park_http_url, "zmq://in-zmq:1".to_string()];
    expected.sort();
    let batches = seen.lock().unwrap();
    assert_eq!(
        batches.len(),
        1,
        "cancelled fan-out must batch completed and in-flight targets into one flush call"
    );
    assert_eq!(batches[0], expected);
    assert!(
        unstarted.seen().is_empty(),
        "queued target past concurrency cap must not have been dispatched"
    );
}

#[tokio::test]
async fn fanout_2xx_flushes_once_and_non_mutating_cancel_does_not_flush() {
    use std::{future::pending, sync::Mutex, time::Duration};

    use async_trait::async_trait;
    use tokio::sync::Notify;

    use crate::calls::{CallFailure, RankReply, RlControlCalls};

    #[derive(Debug)]
    struct ParkCall(Arc<Notify>);
    #[async_trait]
    impl RlControlCalls for ParkCall {
        async fn call(
            &self,
            _: &str,
            _: Option<Value>,
            _: Duration,
        ) -> Result<Vec<RankReply>, CallFailure> {
            self.0.notify_one();
            pending().await
        }
    }

    let ok = FakeEngine::start(StatusCode::OK, json!({}), 0).await;
    let started = Arc::new(Notify::new());
    let mut parked = worker("p1", "zmq://p1:1", RuntimeType::TokenSpeed);
    (parked.connection_mode, parked.control_url) = (ConnectionMode::Zmq, None);
    parked.control_calls = Some(Arc::new(ParkCall(Arc::clone(&started))));

    let workers = vec![worker("ok1", &ok.url, RuntimeType::Sglang), parked];
    let st = state(workers, 2);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook: crate::CacheFlushHook = {
        let seen = Arc::clone(&seen);
        Arc::new(move |mut urls: Vec<String>| {
            let seen = Arc::clone(&seen);
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                Ok(())
            })
        })
    };
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, body) in [
        (
            "/engine/pause_generation?selector=engine%3Dtokenspeed",
            "{}",
        ),
        (
            "/engine/update_weights_from_disk?selector=engine%3Dtokenspeed",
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
            _ = &mut fut => panic!("parked call must stay pending for {uri}"),
            () = started.notified() => {}
        }
        drop(fut);
    }
    #[expect(clippy::disallowed_methods, reason = "test barrier for spawned flush")]
    tokio::spawn(async {}).await.unwrap();
    assert!(
        seen.lock().unwrap().is_empty(),
        "cancelled non-mutating or flush_cache:false fan-out must not flush"
    );

    let resp = app
        .oneshot(
            Request::post("/engine/flush_cache?selector=engine%3Dsglang")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    #[expect(clippy::disallowed_methods, reason = "test barrier for spawned flush")]
    tokio::spawn(async {}).await.unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec![vec![ok.url]],
        "2xx fan-out flush must invoke hook exactly once"
    );
}

#[tokio::test]
async fn fanout_lifecycle_routes_flush_only_succeeded_workers_across_transports() {
    use std::sync::Mutex;

    use crate::{
        calls::RankReply,
        testing::{zmq_worker, FakeCalls},
    };

    let ok = FakeEngine::start(StatusCode::OK, json!({"success": true}), 0).await;
    let err_500 = FakeEngine::start(StatusCode::INTERNAL_SERVER_ERROR, json!({}), 0).await;

    let mut g0 = worker("g0", "grpc://g:30000@0", RuntimeType::Sglang);
    (g0.connection_mode, g0.control_url) = (ConnectionMode::Grpc, Some(ok.url.clone()));
    let mut g1 = worker("g1", "grpc://g:30000@1", RuntimeType::Sglang);
    (g1.connection_mode, g1.control_url) = (ConnectionMode::Grpc, Some(ok.url.clone()));
    let mut g_no_ctl = worker("g-no-ctl", "grpc://no-ctl:30000", RuntimeType::Sglang);
    (g_no_ctl.connection_mode, g_no_ctl.control_url) = (ConnectionMode::Grpc, None);

    let z_ok_calls = FakeCalls::succeeding(1);
    let z_ok = zmq_worker("z-ok", z_ok_calls.clone());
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
    let z_mix = zmq_worker("z-mix", z_mix_calls.clone());
    let z_bad = zmq_worker(
        "z-bad",
        FakeCalls::answering(Ok(vec![RankReply {
            success: false,
            message: "busy".to_string(),
        }])),
    );

    let workers = vec![
        worker("h-ok", &ok.url, RuntimeType::Sglang),
        worker("h-500", &err_500.url, RuntimeType::Sglang),
        g0,
        g1,
        g_no_ctl,
        z_ok,
        z_mix,
        z_bad,
    ];
    let st = state(workers, 4);
    let seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let hook: crate::CacheFlushHook = {
        let seen = Arc::clone(&seen);
        Arc::new(move |mut urls: Vec<String>| {
            let seen = Arc::clone(&seen);
            Box::pin(async move {
                urls.sort();
                seen.lock().unwrap().push(urls);
                Ok(())
            })
        })
    };
    st.set_cache_flush_hook(hook);
    let app = router::<()>(st);

    for (uri, body) in [
        (
            "/engine/release_memory_occupation?selector=model%3Dmock-model",
            r#"{"tags":["weights"]}"#,
        ),
        ("/engine/sleep?selector=model%3Dmock-model&level=0", ""),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::MULTI_STATUS, "{uri}");
        if uri.contains("level=0") {
            let payload = json_body(resp).await;
            let z_fail = payload["failed"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["worker_id"] == "z-ok")
                .expect("z-ok must fail pre-dispatch on sleep?level=0");
            assert_eq!(z_fail["error"], "no_control_endpoint");
            assert_eq!(z_fail["connection_mode"], "zmq");
        }
    }
    assert!(
        seen.lock().unwrap().is_empty(),
        "weights-only release and sleep level=0 fan-outs must not flush: {:?}",
        *seen.lock().unwrap()
    );

    let mut http_and_grpc = vec![
        ok.url.clone(),
        "grpc://g:30000@0".to_string(),
        "grpc://g:30000@1".to_string(),
    ];
    http_and_grpc.sort();
    let mut all_flushing = vec![
        ok.url,
        "grpc://g:30000@0".to_string(),
        "grpc://g:30000@1".to_string(),
        "ipc:///tmp/smg-zmq/z-ok".to_string(),
        "ipc:///tmp/smg-zmq/z-mix".to_string(),
    ];
    all_flushing.sort();
    for (idx, (uri, body, want)) in [
        (
            "/engine/release_memory_occupation?selector=model%3Dmock-model",
            r#"{"tags":["kv_cache"]}"#,
            &all_flushing,
        ),
        (
            "/engine/sleep?selector=model%3Dmock-model&level=2",
            "",
            &http_and_grpc,
        ),
        (
            "/engine/sleep?selector=model%3Dmock-model",
            "",
            &all_flushing,
        ),
        (
            "/engine/reset_prefix_cache?selector=model%3Dmock-model",
            "",
            &all_flushing,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let resp = app
            .clone()
            .oneshot(
                Request::post(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::MULTI_STATUS, "{uri}");
        let payload = json_body(resp).await;
        if uri.contains("level=2") {
            let z_fail = payload["failed"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["worker_id"] == "z-ok")
                .expect("z-ok must fail pre-dispatch on sleep?level=2");
            assert_eq!(z_fail["error"], "no_control_endpoint");
        } else {
            let mix_fail = payload["failed"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["worker_id"] == "z-mix")
                .expect("mixed-rank ZMQ worker must stay in failed[]");
            assert_eq!(mix_fail["error"], "upstream_error");
            assert_eq!(mix_fail["status"], 400);
        }
        let batches = seen.lock().unwrap();
        assert_eq!(batches.len(), idx + 1, "{uri} must batch into one flush");
        assert_eq!(&batches[idx], want, "{uri}");
    }

    let expected_zmq = vec![
        (
            "release_memory_occupation".to_string(),
            Some(json!({"tags": ["weights"]})),
        ),
        (
            "release_memory_occupation".to_string(),
            Some(json!({"tags": ["kv_cache"]})),
        ),
        ("sleep".to_string(), None),
        ("reset_prefix_cache".to_string(), None),
    ];
    for calls in [z_ok_calls, z_mix_calls] {
        let dispatched: Vec<(String, Option<Value>)> =
            calls.seen().into_iter().map(|(m, b, _)| (m, b)).collect();
        assert_eq!(dispatched, expected_zmq);
    }
}
