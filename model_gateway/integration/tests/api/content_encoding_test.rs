#![allow(clippy::unwrap_used)]
//! A JSON body under `gzip` is decoded and read; under a `Content-Encoding`
//! the gateway does not decode it is a 415 in the route's envelope before
//! the body is parsed: the public one on the data plane, the control
//! plane's on the management routes. Behind the wasm hook, a request that
//! names `gzip` and carries no body reads the answer it reads with no module
//! attached.

use std::sync::Arc;

use axum::{
    body::Body,
    http::{
        header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE},
        Request, StatusCode,
    },
};
use smg::{
    config::RouterConfig,
    wasm::module::{MiddlewareAttachPoint, WasmModule, WasmModuleAttachPoint, WasmModuleMeta},
};
use tower::ServiceExt;
use uuid::Uuid;

use crate::common::{
    mock_worker::{HealthStatus, MockWorkerConfig, WorkerType},
    AppTestContext,
};

/// The status, the `Accept-Encoding` header and the body of a POST of `body`
/// to `uri` under the `Content-Encoding` fields `encodings`.
async fn post(
    app: &axum::Router,
    uri: &str,
    encodings: &[&str],
    body: impl Into<Body>,
) -> (StatusCode, Option<String>, serde_json::Value) {
    let mut req = Request::builder()
        .method("POST")
        .uri(uri)
        .header(CONTENT_TYPE, "application/json");
    for encoding in encodings {
        req = req.header(CONTENT_ENCODING, *encoding);
    }
    let resp = app
        .clone()
        .oneshot(req.body(body.into()).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let accept = resp
        .headers()
        .get(ACCEPT_ENCODING)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| serde_json::json!({"not_json": String::from_utf8_lossy(&bytes)}));
    (status, accept, body)
}

/// The chat request of these cases.
const CHAT: &str = r#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}"#;

/// [`CHAT`] as a gzip stream (`gzip -9n`).
const CHAT_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0xca, 0xcd, 0x4f, 0x49,
    0xcd, 0x51, 0xb2, 0x52, 0xca, 0xcd, 0x4f, 0xce, 0xd6, 0x85, 0x70, 0x74, 0x94, 0x72, 0x53, 0x8b,
    0x8b, 0x13, 0xd3, 0x53, 0x8b, 0x95, 0xac, 0xa2, 0xab, 0x95, 0x8a, 0xf2, 0x73, 0x52, 0x95, 0xac,
    0x94, 0x4a, 0x8b, 0x53, 0x8b, 0x94, 0x74, 0x94, 0x92, 0xf3, 0xf3, 0x4a, 0x52, 0xf3, 0x4a, 0x94,
    0xac, 0x94, 0x32, 0x32, 0x95, 0x6a, 0x63, 0x6b, 0x01, 0x89, 0xf0, 0x71, 0x20, 0x42, 0x00, 0x00,
    0x00,
];

/// `{"text":"so","reasoning_parser":"steptml"}` as a gzip stream (`gzip -9n`).
const REASONING_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0x2a, 0x49, 0xad, 0x28,
    0x51, 0xb2, 0x52, 0x2a, 0xce, 0x57, 0xd2, 0x51, 0x2a, 0x4a, 0x4d, 0x2c, 0xce, 0xcf, 0xcb, 0xcc,
    0x4b, 0x8f, 0x2f, 0x48, 0x2c, 0x2a, 0x4e, 0x2d, 0x02, 0x89, 0x97, 0xa4, 0x16, 0x94, 0xe4, 0xe6,
    0x28, 0xd5, 0x02, 0x00, 0xb6, 0x35, 0x39, 0x61, 0x2a, 0x00, 0x00, 0x00,
];

/// A body under `gzip` is decoded and read as the plain body is, on the
/// chat route and on a management route, and the worker answers it; a body
/// that is not a gzip stream is a 400 in the route's envelope that says so.
#[tokio::test]
async fn a_gzip_body_is_read_on_both_planes_and_a_broken_one_is_a_400() {
    let ctx = AppTestContext::new(vec![MockWorkerConfig {
        port: 18135,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }])
    .await;
    let app = ctx.create_app();

    let (status, accept, body) = post(&app, "/v1/chat/completions", &["gzip"], CHAT_GZIP).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(accept, None, "{body}");
    assert!(body.get("choices").is_some(), "{body}");

    let (status, _, body) = post(&app, "/parse/reasoning", &["gzip"], REASONING_GZIP).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.get("reasoning_text").is_some(), "{body}");

    let (status, accept, body) = post(&app, "/v1/chat/completions", &["gzip"], CHAT).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(accept, None, "{body}");
    assert_eq!(body["error"]["code"], "json_parse_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("not a valid gzip stream"),
        "{body}"
    );

    let (status, _, body) = post(&app, "/parse/reasoning", &["gzip"], "{}").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["code"], "BAD_REQUEST", "{body}");
    assert!(
        body["error"]
            .as_str()
            .unwrap_or("")
            .contains("not a valid gzip stream"),
        "{body}"
    );
    ctx.shutdown().await;
}

/// A body under a coding the gateway does not decode is a 415 naming the
/// encoding, with `Accept-Encoding: identity`, in the public envelope on the
/// chat route (`json_parse_error`) and in the control plane's on the worker
/// route (`UNSUPPORTED_MEDIA_TYPE`), in whichever field of a repeated header
/// the encoding stands; `identity` is no encoding and the body is read as
/// before.
#[tokio::test]
async fn a_body_under_a_coding_the_gateway_does_not_decode_is_a_415_on_both_planes() {
    let ctx = AppTestContext::new(vec![MockWorkerConfig {
        port: 18134,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }])
    .await;
    let app = ctx.create_app();

    for encodings in [&["br"][..], &["identity", "br"][..]] {
        let (status, accept, body) = post(&app, "/v1/chat/completions", encodings, CHAT).await;
        assert_eq!(
            status,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "{encodings:?}: {body}"
        );
        assert_eq!(accept.as_deref(), Some("identity"), "{encodings:?}");
        assert_eq!(
            body["error"]["code"], "json_parse_error",
            "{encodings:?}: {body}"
        );
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("br"),
            "{encodings:?}: {body}"
        );
    }

    let (status, accept, body) =
        post(&app, "/workers", &["br"], r#"{"url":"http://127.0.0.1:1"}"#).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{body}");
    assert_eq!(accept.as_deref(), Some("identity"), "{body}");
    assert_eq!(body["code"], "UNSUPPORTED_MEDIA_TYPE", "{body}");
    assert!(
        body["error"].as_str().unwrap_or("").contains("br"),
        "{body}"
    );

    let (status, accept, body) = post(&app, "/v1/chat/completions", &["identity"], CHAT).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(accept, None, "{body}");
    assert!(body.get("choices").is_some(), "{body}");
    ctx.shutdown().await;
}

/// The module of the hook's unit cases: a valid component that exports
/// nothing, attached at the request hook and at the response hook, so
/// running it yields no action.
fn inert_module() -> WasmModule {
    use wasm_encoder::{Component, Module, ModuleSection, TypeSection};
    let mut module = Module::new();
    module.section(&TypeSection::new());
    let mut component = Component::new();
    component.section(&ModuleSection(&module));
    let bytes = component.as_slice().to_vec();
    WasmModule {
        module_uuid: Uuid::now_v7(),
        module_meta: WasmModuleMeta {
            name: "inert".to_string(),
            file_path: String::new(),
            sha256_hash: [0; 32],
            size_bytes: bytes.len() as u64,
            created_at: 0,
            last_accessed_at: 0,
            access_count: 0,
            attach_points: vec![
                WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
                WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
            ],
            wasm_bytes: Arc::new(bytes),
        },
    }
}

/// Behind the wasm hook, a `GET` that names `gzip` and carries no body reads
/// the same answer with a module attached as without one: a wire of no byte
/// is a body of no byte, and the route, which reads no body, answers the
/// conversation it holds. The module runs on it as often as on a plain
/// `GET`: neither hook passes it by.
#[tokio::test]
async fn a_get_that_names_gzip_reads_the_same_answer_with_a_module_attached_as_without() {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        .port(3016)
        .max_payload_size(256 * 1024 * 1024)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .enable_wasm(true)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    /// A step of the case under a bound: one that never ends is a failure
    /// that names it.
    async fn within<T>(what: &str, step: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(std::time::Duration::from_secs(20), step)
            .await
            .unwrap_or_else(|_| panic!("{what} did not end"))
    }
    let ctx = within(
        "the context",
        AppTestContext::new_with_config(config, vec![]),
    )
    .await;
    let app = ctx.create_app();
    let manager = ctx
        .app_context
        .wasm_manager
        .clone()
        .expect("a context with wasm enabled holds a module manager");

    let (status, _, created) = within(
        "the create",
        post(&app, "/v1/conversations", &[], r#"{"metadata":{"a":"b"}}"#),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{created}");
    let uri = format!("/v1/conversations/{}", created["id"].as_str().unwrap());
    let get = |gzip: bool| {
        let mut request = Request::builder().method("GET").uri(uri.as_str());
        if gzip {
            request = request.header(CONTENT_ENCODING, "gzip");
        }
        let app = app.clone();
        async move {
            let response = app
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            (status, body)
        }
    };

    let unhooked = within("the GET with no module attached", get(true)).await;
    assert_eq!(unhooked.0, StatusCode::OK, "{:?}", unhooked.1);
    assert_eq!(manager.get_metrics().0, 0, "no module is attached");

    manager
        .register_module_internal(inert_module())
        .expect("the inert module registers");
    let plain = within("the plain GET with a module attached", get(false)).await;
    assert_eq!(plain, unhooked);
    let plain_runs = manager.get_metrics().0;
    assert!(plain_runs > 0, "the module ran on the plain GET");
    let hooked = within("the GET under gzip with a module attached", get(true)).await;
    assert_eq!(hooked, unhooked);
    assert_eq!(
        manager.get_metrics().0 - plain_runs,
        plain_runs,
        "the GET under gzip runs the module as often as the plain one"
    );
    within("the shutdown", Box::pin(ctx.shutdown())).await;
}
