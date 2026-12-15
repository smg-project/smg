//! Exercise priority admission from tenant resolution through the response body's permit.
//! `WorkerCapacity` gets one slot from the healthy mock's `max_running_requests`.
//! `--max-concurrent-requests` is a fallback here only when no workers are healthy.
//!
//! A `/generate` arrival at `HoldGate` confirms the request holds a slot. The parked handler
//! sends no bytes until released, preserving the pre-TTFT window required for preemption.

use std::{io::Write, sync::Arc, time::Duration};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use portpicker::pick_unused_port;
use serde_json::{json, Value};
use serial_test::serial;
use smg::config::RouterConfig;
use tempfile::NamedTempFile;
use tower::ServiceExt;

use crate::common::{
    mock_worker::{
        set_scheduler_controls, HealthStatus, HoldGate, MockWorkerConfig, SchedulerControls,
        WorkerType,
    },
    AppTestContext,
};

#[derive(Clone, Copy)]
struct ClassYaml {
    queue_size: u32,
    queue_timeout_secs: u64,
    starvation_threshold_secs: u64,
    can_preempt: bool,
    reserved_floor: u16,
}

impl ClassYaml {
    /// The built-in Interactive (128) and System (32) floors exceed one slot together, forcing
    /// legacy admission. A high starvation threshold prevents promotion unless a test lowers it.
    const fn base() -> Self {
        Self {
            queue_size: 64,
            queue_timeout_secs: 30,
            starvation_threshold_secs: 3600,
            can_preempt: false,
            reserved_floor: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SchedulerYaml {
    bulk: ClassYaml,
    default: ClassYaml,
    interactive: ClassYaml,
    system: ClassYaml,
}

impl SchedulerYaml {
    const fn base() -> Self {
        Self {
            bulk: ClassYaml::base(),
            default: ClassYaml::base(),
            interactive: ClassYaml::base(),
            system: ClassYaml::base(),
        }
    }
}

/// Keep the file alive through `create_app()`. The scheduler reads it once at build time,
/// and dropping the handle removes it.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn write_scheduler_yaml(cfg: &SchedulerYaml) -> NamedTempFile {
    fn class_block(name: &str, c: &ClassYaml) -> String {
        format!(
            "  {name}:\n    reserved_floor: {}\n    queue_size: {}\n    queue_timeout_secs: {}\n    \
             starvation_threshold_secs: {}\n    can_preempt: {}\n",
            c.reserved_floor,
            c.queue_size,
            c.queue_timeout_secs,
            c.starvation_threshold_secs,
            c.can_preempt,
        )
    }

    let mut yaml = String::from("classes:\n");
    yaml.push_str(&class_block("bulk", &cfg.bulk));
    yaml.push_str(&class_block("default", &cfg.default));
    yaml.push_str(&class_block("interactive", &cfg.interactive));
    yaml.push_str(&class_block("system", &cfg.system));

    let mut file = NamedTempFile::new().expect("create temp scheduler YAML");
    file.write_all(yaml.as_bytes())
        .expect("write scheduler YAML");
    file.flush().expect("flush scheduler YAML");
    file
}

/// `default_max_class` caps the priority of anonymous requests.
fn scheduler_config(port: u16, default_max_class: &str, yaml_path: &str) -> RouterConfig {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        .port(port)
        .max_payload_size(256 * 1024 * 1024)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        // Keep this positive in case the rate limiter or legacy fallback needs it.
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .priority_scheduler_enabled(true)
        .priority_scheduler_default_max_class(default_max_class)
        .priority_scheduler_config(Some(yaml_path.to_string()))
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config
}

/// Register controls before binding because handlers look them up by port.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn scheduler_worker(capacity: u16, gate: Option<&Arc<HoldGate>>) -> MockWorkerConfig {
    let port = pick_unused_port().expect("a free port for the mock worker");
    set_scheduler_controls(
        port,
        SchedulerControls {
            max_running_requests: Some(capacity),
            hold_gate: gate.map(Arc::clone),
        },
    );
    MockWorkerConfig {
        port,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }
}

#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn generate_request(text: &str, priority: Option<&str>) -> Request<Body> {
    let payload = json!({ "text": text, "stream": false });
    let mut builder = Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json");
    if let Some(p) = priority {
        builder = builder.header("x-smg-priority", p);
    }
    builder
        .body(Body::from(
            serde_json::to_string(&payload).expect("serialize body"),
        ))
        .expect("build request")
}

fn error_code(resp: &axum::response::Response) -> Option<String> {
    resp.headers()
        .get("x-smg-error-code")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

/// Draining the body also releases any scheduler permit it holds.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("read response body");
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// If capacity exceeds one, a probe could park indefinitely on `HoldGate`. This timeout
/// helps diagnose that mismatch independently of the scheduler's queue deadline.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn send(app: &axum::Router, req: Request<Body>) -> axum::response::Response {
    tokio::time::timeout(Duration::from_secs(8), app.clone().oneshot(req))
        .await
        .expect("request did not complete in time (scheduler capacity likely exceeded 1)")
        .expect("router service is infallible")
}

/// A capacity or configuration mismatch can prevent the expected arrivals.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn wait_arrivals(gate: &Arc<HoldGate>, n: u32) {
    tokio::time::timeout(Duration::from_secs(8), gate.wait_for_arrivals(n))
        .await
        .expect("expected handler arrivals never reached the worker");
}

#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn join(
    handle: tokio::task::JoinHandle<axum::response::Response>,
) -> axum::response::Response {
    tokio::time::timeout(Duration::from_secs(8), handle)
        .await
        .expect("spawned request did not complete in time")
        .expect("spawned request task panicked")
}

#[expect(
    clippy::disallowed_methods,
    reason = "test infra: holds a request open in a spawned task"
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn queue_full_returns_429() {
    let mut yaml = SchedulerYaml::base();
    yaml.default.queue_size = 0;
    let yaml_file = write_scheduler_yaml(&yaml);
    let config = scheduler_config(3601, "default", yaml_file.path().to_str().unwrap());

    let gate = HoldGate::new();
    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, Some(&gate))]).await;
    let app = ctx.create_app();

    let held_app = app.clone();
    let held = tokio::spawn(async move {
        held_app
            .oneshot(generate_request("held", None))
            .await
            .unwrap()
    });
    wait_arrivals(&gate, 1).await;

    let resp = send(&app, generate_request("probe", None)).await;
    assert_eq!(
        resp.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "queue full must map to 429"
    );
    assert_eq!(error_code(&resp).as_deref(), Some("scheduler_queue_full"));
    assert_eq!(
        resp.headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap()),
        Some("2"),
        "queue-full 429 must carry Retry-After: 2"
    );
    let body = body_json(resp).await;
    assert_eq!(body["error"]["code"], "scheduler_queue_full");

    gate.release();
    let held_resp = join(held).await;
    assert_eq!(held_resp.status(), StatusCode::OK);
    let _ = body_json(held_resp).await;

    ctx.shutdown().await;
}

#[expect(
    clippy::disallowed_methods,
    reason = "test infra: holds a request open in a spawned task"
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn queue_timeout_returns_503() {
    let mut yaml = SchedulerYaml::base();
    yaml.default.queue_size = 4;
    yaml.default.queue_timeout_secs = 1;
    let yaml_file = write_scheduler_yaml(&yaml);
    let config = scheduler_config(3602, "default", yaml_file.path().to_str().unwrap());

    let gate = HoldGate::new();
    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, Some(&gate))]).await;
    let app = ctx.create_app();

    let held_app = app.clone();
    let held = tokio::spawn(async move {
        held_app
            .oneshot(generate_request("held", None))
            .await
            .unwrap()
    });
    wait_arrivals(&gate, 1).await;

    // Hold the slot through the probe's queue deadline to force the timeout.
    let resp = send(&app, generate_request("probe", None)).await;
    assert_eq!(
        resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "queue timeout must map to 503"
    );
    assert_eq!(
        resp.headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap()),
        Some("2"),
        "queue-timeout 503 must carry Retry-After: 2"
    );
    assert_eq!(
        error_code(&resp).as_deref(),
        Some("scheduler_queue_timeout")
    );

    gate.release();
    let held_resp = join(held).await;
    assert_eq!(held_resp.status(), StatusCode::OK);
    let _ = body_json(held_resp).await;

    ctx.shutdown().await;
}

#[expect(
    clippy::disallowed_methods,
    reason = "test infra: holds requests open in spawned tasks"
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn preemption_evicts_bulk_and_serves_high_priority() {
    let mut yaml = SchedulerYaml::base();
    // Interactive may preempt by default in the scheduler. Give it time to wait in the
    // queue if the victim's slot takes longer than the 50 ms preemption budget to free.
    yaml.interactive.can_preempt = true;
    yaml.interactive.queue_size = 4;
    yaml.interactive.queue_timeout_secs = 30;
    yaml.bulk.queue_size = 4;
    yaml.bulk.queue_timeout_secs = 30;
    let yaml_file = write_scheduler_yaml(&yaml);
    // default_max_class = system so the interactive header is *not* clamped.
    let config = scheduler_config(3603, "system", yaml_file.path().to_str().unwrap());

    let gate = HoldGate::new();
    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, Some(&gate))]).await;
    let app = ctx.create_app();

    let bulk_app = app.clone();
    let bulk = tokio::spawn(async move {
        bulk_app
            .oneshot(generate_request("bulk", Some("bulk")))
            .await
            .unwrap()
    });
    wait_arrivals(&gate, 1).await;

    let vip_app = app.clone();
    let vip = tokio::spawn(async move {
        vip_app
            .oneshot(generate_request("vip", Some("interactive")))
            .await
            .unwrap()
    });

    let bulk_resp = join(bulk).await;
    assert_eq!(
        bulk_resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "preempted request must map to 503"
    );
    assert_eq!(
        bulk_resp
            .headers()
            .get("x-smg-preempted")
            .and_then(|v| v.to_str().ok()),
        Some("true"),
        "preemption 503 must carry X-SMG-Preempted: true"
    );
    assert_eq!(
        bulk_resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
        Some("1"),
        "preemption 503 must carry Retry-After: 1"
    );
    // The local 503 from `PreemptionGuard` carries no permit. The victim has already
    // released its slot by the time we drain the body.
    let _ = body_json(bulk_resp).await;

    // Wait for the interactive request to hold the slot before releasing the gate.
    wait_arrivals(&gate, 1).await;
    gate.release();

    let vip_resp = join(vip).await;
    assert_eq!(
        vip_resp.status(),
        StatusCode::OK,
        "the preempting interactive request must be served"
    );
    let _ = body_json(vip_resp).await;

    ctx.shutdown().await;
}

/// With `default_max_class = default`, clamp an anonymous request for System to Default
/// before checking whether it can preempt Bulk.
#[expect(
    clippy::disallowed_methods,
    reason = "test infra: holds a request open in a spawned task"
)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn tenant_clamp_strips_system_header_of_preemption_power() {
    let mut yaml = SchedulerYaml::base();
    yaml.system.can_preempt = true;
    yaml.interactive.can_preempt = true;
    yaml.default.queue_size = 0;
    yaml.bulk.queue_size = 4;
    yaml.bulk.queue_timeout_secs = 30;
    let yaml_file = write_scheduler_yaml(&yaml);
    let config = scheduler_config(3604, "default", yaml_file.path().to_str().unwrap());

    let gate = HoldGate::new();
    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, Some(&gate))]).await;
    let app = ctx.create_app();

    let bulk_app = app.clone();
    let bulk = tokio::spawn(async move {
        bulk_app
            .oneshot(generate_request("bulk", Some("bulk")))
            .await
            .unwrap()
    });
    wait_arrivals(&gate, 1).await;

    let resp = send(&app, generate_request("probe", Some("system"))).await;
    assert_eq!(
        resp.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "clamped system→default request must not preempt; it should be queue-rejected"
    );
    assert_eq!(error_code(&resp).as_deref(), Some("scheduler_queue_full"));
    let _ = body_json(resp).await;

    assert!(
        !bulk.is_finished(),
        "the bulk request must not have been preempted by a clamped request"
    );

    gate.release();
    let bulk_resp = join(bulk).await;
    assert_eq!(
        bulk_resp.status(),
        StatusCode::OK,
        "bulk completes normally once released"
    );
    assert!(
        bulk_resp.headers().get("x-smg-preempted").is_none(),
        "bulk was never preempted, so it must not carry the preemption header"
    );
    let _ = body_json(bulk_resp).await;

    ctx.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn slot_frees_after_response_drains() {
    let mut yaml = SchedulerYaml::base();
    // With one slot, a leak would send the second request to the queue and quickly yield a 503.
    yaml.default.queue_size = 1;
    yaml.default.queue_timeout_secs = 2;
    let yaml_file = write_scheduler_yaml(&yaml);
    let config = scheduler_config(3605, "default", yaml_file.path().to_str().unwrap());

    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, None)]).await;
    let app = ctx.create_app();

    let first = send(&app, generate_request("first", None)).await;
    assert_eq!(first.status(), StatusCode::OK);
    let _ = body_json(first).await;

    let second = send(&app, generate_request("second", None)).await;
    assert_eq!(
        second.status(),
        StatusCode::OK,
        "slot must be reusable after the prior response drained"
    );
    let _ = body_json(second).await;

    ctx.shutdown().await;
}

/// Interactive reserves the only slot. With no Interactive traffic or slot release, only
/// the dispatcher's periodic starvation override can admit the queued Bulk request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial]
async fn starvation_override_promotes_aged_bulk_request() {
    let mut yaml = SchedulerYaml::base();
    // Reservations may equal capacity without triggering legacy admission.
    yaml.interactive.reserved_floor = 1;
    yaml.bulk.starvation_threshold_secs = 1;
    yaml.bulk.queue_size = 4;
    yaml.bulk.queue_timeout_secs = 30; // must outlast the ~1–2s promotion delay
    let yaml_file = write_scheduler_yaml(&yaml);
    let config = scheduler_config(3606, "bulk", yaml_file.path().to_str().unwrap());

    let ctx = AppTestContext::new_with_config(config, vec![scheduler_worker(1, None)]).await;
    let app = ctx.create_app();

    let resp = tokio::time::timeout(
        Duration::from_secs(10),
        app.clone()
            .oneshot(generate_request("starved-bulk", Some("bulk"))),
    )
    .await
    .expect("starvation override should admit the bulk request well within 10s")
    .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "aged bulk request must be promoted past the unused reservation"
    );
    let _ = body_json(resp).await;

    ctx.shutdown().await;
}
