use std::sync::Arc;

use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use openai_protocol::worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType};
use serde_json::Value;
use tower::ServiceExt;

use super::*;
use crate::{
    config::RlConfig,
    router,
    state::RlState,
    testing::{worker, zmq_worker, FakeCalls, FakeView},
};

fn state(workers: Vec<RlWorkerInfo>) -> Arc<RlState> {
    Arc::new(RlState::new(
        Arc::new(FakeView(workers)),
        RlConfig::default(),
    ))
}

async fn json_body(resp: Response) -> Value {
    serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap()
}

#[test]
fn collapse_groups_dp_ranks_and_sorts() {
    let ws = vec![
        worker("b1", "http://b:1@1", RuntimeType::Sglang),
        worker("a0", "http://a:1", RuntimeType::Sglang),
        worker("b0", "http://b:1@0", RuntimeType::Sglang),
        worker("b2", "http://b:1@2", RuntimeType::Sglang),
    ];
    let rows = collapse(ws);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].0.id, "a0");
    assert_eq!(rows[0].1, 1);
    assert_eq!(rows[1].0.id, "b0", "lowest rank wins");
    assert_eq!(rows[1].1, 3);
}

#[tokio::test]
async fn collapse_keeps_non_dp_worker_sharing_a_dp_base_url() {
    let ws = vec![
        worker("n", "http://b:1", RuntimeType::Sglang),
        worker("r0", "http://b:1@0", RuntimeType::Sglang),
        worker("r1", "http://b:1@1", RuntimeType::Sglang),
    ];
    let rows = collapse(ws.clone());
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].0.id, "n");
    assert_eq!(rows[0].1, 1);
    assert_eq!(rows[1].0.id, "r0");
    assert_eq!(rows[1].1, 2);

    let app = router::<()>(state(ws));

    let resp = app
        .clone()
        .oneshot(Request::get("/workers/r1").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["dp_ranks"], 2);

    let resp = app
        .oneshot(Request::get("/workers/n").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["dp_ranks"], 1);
}

#[test]
fn merged_labels_add_synthetic_keys_that_shadow() {
    let mut w = worker("w1", "http://a:1", RuntimeType::Vllm);
    w.labels.insert("engine".to_string(), "spoofed".to_string());
    w.labels.insert("role".to_string(), "reward".to_string());
    let m = merged_labels(&w);
    assert_eq!(m["engine"], "vllm");
    assert_eq!(m["id"], "w1");
    assert_eq!(m["url"], "http://a:1");
    assert_eq!(m["model"], "mock-model");
    assert_eq!(m["health"], "ready");
    assert_eq!(m["weight_version"], "default");
    assert_eq!(m["role"], "reward");
    assert_eq!(m["tp_size"], "1");
}

#[tokio::test]
async fn list_reports_the_protocol_version() {
    let app = router::<()>(state(vec![worker("w1", "http://a:1", RuntimeType::Sglang)]));
    let resp = app
        .oneshot(Request::get("/workers").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["protocol_version"], 1);
}

#[tokio::test]
async fn list_and_get_workers() {
    let mut w = worker("w1", "http://a:1", RuntimeType::Sglang);
    w.labels.insert("tp_size".to_string(), "x".to_string());
    w.labels.insert("version".to_string(), "0.5.15".to_string());
    let app = router::<()>(state(vec![w]));

    let resp = app
        .clone()
        .oneshot(Request::get("/workers").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["total"], 1);
    let e = &body["workers"][0];
    assert_eq!(e["id"], "w1");
    assert_eq!(e["engine"], "sglang");
    assert_eq!(e["engine_version"], "0.5.15");
    assert_eq!(e["tp_size"], Value::Null, "garbage label -> null");
    assert_eq!(e["dp_size"], 1);
    assert_eq!(e["dp_ranks"], 1);
    assert_eq!(e["health"], "ready");
    assert_eq!(e["weight_version"], "default");
    assert_eq!(e["capabilities"]["source"], "static");
    assert_eq!(e["capabilities"]["pause_modes"][0], "abort");

    let resp = app
        .clone()
        .oneshot(Request::get("/workers/w1").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .oneshot(Request::get("/workers/nope").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn entry_reports_the_control_url() {
    let mut g = worker("g1", "grpc://a:1", RuntimeType::TokenSpeed);
    g.connection_mode = ConnectionMode::Grpc;
    g.control_url = Some("http://a:40100".to_string());
    let mut n = worker("n1", "grpc://b:1", RuntimeType::TokenSpeed);
    n.connection_mode = ConnectionMode::Grpc;
    n.control_url = None;
    let z = zmq_worker("z1", FakeCalls::succeeding(1));
    let app = router::<()>(state(vec![g, n, z]));
    let resp = app
        .oneshot(Request::get("/workers").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let body = json_body(resp).await;
    let by_id = |id: &str| {
        body["workers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w["id"] == id)
            .cloned()
            .unwrap()
    };
    assert_eq!(by_id("g1")["control_url"], "http://a:40100");
    assert_eq!(by_id("n1")["control_url"], Value::Null);
    assert_eq!(by_id("g1")["engine"], "tokenspeed");
    assert_eq!(by_id("z1")["control_url"], Value::Null);
    assert_eq!(by_id("z1")["engine_control_calls"], true);
    assert_eq!(by_id("n1").get("engine_control_calls"), None);
}

#[test]
fn enum_str_matches_serde_json_value_for_all_variants_and_fallbacks() {
    fn reference<T: Serialize>(v: &T) -> String {
        serde_json::to_value(v)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string())
    }

    for runtime in [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ] {
        assert_eq!(enum_str(&runtime), reference(&runtime), "{runtime:?}");
    }
    for wt in [
        WorkerType::Regular,
        WorkerType::Prefill,
        WorkerType::Decode,
        WorkerType::Encode,
    ] {
        assert_eq!(enum_str(&wt), reference(&wt), "{wt:?}");
    }
    for mode in [
        ConnectionMode::Http,
        ConnectionMode::Grpc,
        ConnectionMode::Zmq,
    ] {
        assert_eq!(enum_str(&mode), reference(&mode), "{mode:?}");
    }
    for status in [
        WorkerStatus::Pending,
        WorkerStatus::Ready,
        WorkerStatus::NotReady,
        WorkerStatus::Failed,
        WorkerStatus::Draining,
    ] {
        assert_eq!(enum_str(&status), reference(&status), "{status:?}");
    }

    // Custom string Serialize, char, Option::Some, and newtype struct wrappers.
    struct CustomStr(&'static str);
    impl Serialize for CustomStr {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            s.serialize_str(self.0)
        }
    }
    #[derive(Serialize)]
    struct Newtype(WorkerType);
    #[derive(Serialize)]
    enum NonUnit {
        Newtype(u32),
        Tuple(u32, u32),
        Struct { x: u32 },
    }
    #[derive(Serialize)]
    struct PlainStruct {
        a: u32,
    }

    assert_eq!(
        enum_str(&CustomStr("custom")),
        reference(&CustomStr("custom"))
    );
    assert_eq!(enum_str(&'x'), reference(&'x'));
    assert_eq!(
        enum_str(&Some(WorkerType::Decode)),
        reference(&Some(WorkerType::Decode))
    );
    assert_eq!(
        enum_str(&Newtype(WorkerType::Encode)),
        reference(&Newtype(WorkerType::Encode))
    );
    assert_eq!(enum_str(&None::<WorkerType>), "unknown");
    assert_eq!(enum_str(&42u32), "unknown");
    assert_eq!(enum_str(&true), "unknown");
    assert_eq!(enum_str(&vec![1u32, 2]), "unknown");
    assert_eq!(enum_str(&PlainStruct { a: 1 }), "unknown");
    assert_eq!(enum_str(&NonUnit::Newtype(1)), "unknown");
    assert_eq!(enum_str(&NonUnit::Tuple(1, 2)), "unknown");
    assert_eq!(enum_str(&NonUnit::Struct { x: 1 }), "unknown");
}

#[test]
fn merged_labels_preserves_user_labels_and_shadows_all_synthetic_keys() {
    let mut w = worker("w2", "http://b:2@1", RuntimeType::Unspecified);
    w.base_url = "http://b:2".to_string();
    w.worker_type = WorkerType::Decode;
    w.connection_mode = ConnectionMode::Grpc;
    w.status = WorkerStatus::Draining;
    for key in [
        "id",
        "url",
        "base_url",
        "engine",
        "model",
        "worker_type",
        "connection_mode",
        "health",
    ] {
        w.labels.insert(key.to_string(), "spoofed".to_string());
    }
    w.labels
        .insert("weight_version".to_string(), "v7".to_string());
    w.labels.insert("role".to_string(), "actor".to_string());
    w.labels.insert("rack".to_string(), "r4".to_string());

    let m = merged_labels(&w);
    assert_eq!(m["id"], "w2");
    assert_eq!(m["url"], "http://b:2@1");
    assert_eq!(m["base_url"], "http://b:2");
    assert_eq!(m["engine"], "unknown");
    assert_eq!(m["model"], "mock-model");
    assert_eq!(m["worker_type"], "decode");
    assert_eq!(m["connection_mode"], "grpc");
    assert_eq!(m["health"], "draining");
    assert_eq!(m["weight_version"], "v7");
    assert_eq!(m["role"], "actor");
    assert_eq!(m["rack"], "r4");

    w.labels.remove("weight_version");
    w.labels.remove("role");
    let m2 = merged_labels(&w);
    assert!(!m2.contains_key("weight_version"));
    assert!(!m2.contains_key("role"));
}
