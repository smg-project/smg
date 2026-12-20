//! On restart, probe promotion must put an open breaker on trial so requests can succeed
//! without waiting for the gateway's breaker timeout (60 s by default).
//!
//! `RefusedAddress::reserve_shared` needs a Unix socket option to keep the port reserved
//! but refusing connections between engine runs.

#![cfg(unix)]

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use axum::{body::to_bytes, response::Response};
use openai_protocol::{
    completion::CompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg::{
    config::{RetryConfig, RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory, RouterTrait},
    tenant::TenantKey,
};
use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        manager::{WorkerManager, WorkerManagerConfig},
    },
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    test_support::RefusedAddress,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::oneshot,
    task::JoinHandle,
};

use crate::common;

const MODEL: &str = "restart-test-model";

const PROBE_INTERVAL: Duration = Duration::from_secs(1);
/// When a demoted worker needs two passes, the first brings the next probe forward
/// to one timeout later.
const PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// Far longer than the test: the breaker's own timeout must play no part.
const BREAKER_TIMEOUT: Duration = Duration::from_secs(600);
const RECOVERY_BOUND: Duration = Duration::from_secs(10);

/// Stopping the mock closes its listener and connections like a killed engine.
struct MockEngine {
    stop: oneshot::Sender<()>,
    served: JoinHandle<()>,
}

impl MockEngine {
    #[expect(
        clippy::disallowed_methods,
        reason = "test helper: the mock engine's serve task ends with its stop signal, \
                  which the test sends before it returns"
    )]
    fn start(address: &RefusedAddress) -> Self {
        let listener = address.listen_shared();
        let port = address.port();
        let cfg = Arc::new(mock_worker::config::Config {
            admin_port: None,
            context_length: 32768,
            host: "127.0.0.1".to_string(),
            http_base_port: 0,
            http_count: 0,
            grpc_base_port: port,
            grpc_count: 1,
            zmq_handshake: None,
            zmq_count: 0,
            zmq_start_index: 0,
            model_id: MODEL.to_string(),
            tokenizer_path: MODEL.to_string(),
            gen_delay: Duration::ZERO,
            output_tokens: 3,
            realistic: false,
            engine: mock_worker::engine::EngineParams::default(),
            ..mock_worker::config::Config::default()
        });
        let (stop, stopped) = oneshot::channel();
        let served = tokio::spawn(mock_worker::grpc::serve_with_listener_until(
            cfg,
            listener,
            async move {
                let _ = stopped.await;
            },
        ));
        Self { stop, served }
    }

    async fn kill(self) {
        let _ = self.stop.send(());
        let _ = self.served.await;
    }
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a malformed fixture request fails the fixture"
)]
fn completion_request() -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "prompt": "Hello world",
        "max_tokens": 4,
        "stream": false,
    }))
    .expect("completion request")
}

async fn request(router: &dyn RouterTrait) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("restart-test-tenant"));
    router
        .route_completion(None, &tenant, completion_request(), MODEL)
        .await
}

async fn request_status(router: &dyn RouterTrait) -> u16 {
    request(router).await.status().as_u16()
}

/// One failed probe demotes the worker and one pass promotes it. The breaker opens after
/// `breaker_failures` failed requests. Pass `None` to disable retries.
async fn build_router(
    port: u16,
    breaker_failures: u32,
    retries: Option<RetryConfig>,
) -> (Box<dyn RouterTrait>, Arc<dyn Worker>, WorkerManager) {
    build_router_with(port, breaker_failures, retries, 1, PROBE_INTERVAL).await
}

/// Round robin opens no stream, and the gateway skips demoted workers when polling load.
/// Until promotion, only passing probes record contact with the restarted engine.
#[expect(
    clippy::expect_used,
    reason = "test helper: a router that does not build fails the fixture"
)]
async fn build_router_with(
    port: u16,
    breaker_failures: u32,
    retries: Option<RetryConfig>,
    success_threshold: u32,
    probe_interval: Duration,
) -> (Box<dyn RouterTrait>, Arc<dyn Worker>, WorkerManager) {
    let builder = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .round_robin_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024);
    let builder = match retries {
        Some(retries) => builder.retry_config(retries),
        None => builder.disable_retries(),
    };
    let mut config = builder.build_unchecked();
    config.health_check.disable_health_check = false;

    let app_context = common::create_test_context_with_mock_tokenizer(config, MODEL).await;

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                timeout_secs: PROBE_TIMEOUT.as_secs(),
                check_interval_secs: probe_interval.as_secs(),
                success_threshold,
                failure_threshold: 1,
                disable_health_check: false,
                drain_settle_secs: 0,
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: breaker_failures,
                success_threshold: 1,
                timeout_duration: BREAKER_TIMEOUT,
                window_duration: BREAKER_TIMEOUT,
            })
            .build(),
    );
    app_context
        .worker_registry
        .register(worker.clone())
        .expect("register the worker");
    let manager = WorkerManager::start(
        app_context.worker_registry.clone(),
        WorkerManagerConfig {
            default_check_interval_secs: probe_interval.as_secs(),
            remove_unhealthy: smg::config::UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let router = RouterFactory::create_router(&app_context)
        .await
        .expect("gRPC router");
    (router, worker, manager)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restarted_worker_is_routable_when_its_probes_pass_again() {
    let address = RefusedAddress::reserve_shared();
    let port = address.port();
    let engine = MockEngine::start(&address);
    let (router, worker, mut manager) = build_router(port, 1, None).await;

    common::wait_until("the worker's first promotion", RECOVERY_BOUND, || {
        worker.status() == WorkerStatus::Ready
    })
    .await;
    assert_eq!(request_status(router.as_ref()).await, 200);

    // If a request hits the dead engine first, it opens the breaker. If a probe demotes
    // the worker first, requests are refused before the breaker sees a failure.
    engine.kill().await;
    for _ in 0..20 {
        if worker.circuit_breaker_state() == CircuitState::Open
            || worker.status() != WorkerStatus::Ready
        {
            break;
        }
        let _ = request_status(router.as_ref()).await;
    }
    if worker.circuit_breaker_state() != CircuitState::Open {
        assert_ne!(
            worker.status(),
            WorkerStatus::Ready,
            "twenty requests to a dead engine left the worker ready and its breaker closed"
        );
        // Record the missed request failure so the worker's breaker is open at the restart.
        worker.record_circuit_breaker_outcome(false);
    }
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    common::wait_until("the worker's demotion", RECOVERY_BOUND, || {
        worker.status() != WorkerStatus::Ready
    })
    .await;
    assert_eq!(request_status(router.as_ref()).await, 503);

    let restarted = Instant::now();
    let engine = MockEngine::start(&address);
    let mut first_success = None;
    while restarted.elapsed() < RECOVERY_BOUND {
        if request_status(router.as_ref()).await == 200 {
            first_success = Some(restarted.elapsed());
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let first_success = first_success.unwrap_or_else(|| {
        panic!(
            "no request succeeded within {RECOVERY_BOUND:?} of the restart (worker {:?}, breaker {:?}): \
             the worker waits for the breaker's timeout",
            worker.status(),
            worker.circuit_breaker_state()
        )
    });
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert_ne!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "the promotion put the breaker on trial and the successes closed it"
    );
    assert!(
        first_success < RECOVERY_BOUND,
        "first success {first_success:?} after the restart"
    );

    engine.kill().await;
    manager.shutdown().await;
}

/// Restart just after demotion so the first probe is due a full interval later.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_kept_worker_returns_within_one_interval_under_a_success_threshold_of_two() {
    const INTERVAL: Duration = Duration::from_secs(3);
    let address = RefusedAddress::reserve_shared();
    let port = address.port();
    let engine = MockEngine::start(&address);
    let (router, worker, mut manager) = build_router_with(port, 1, None, 2, INTERVAL).await;

    common::wait_until("the worker's first promotion", RECOVERY_BOUND, || {
        worker.status() == WorkerStatus::Ready
    })
    .await;
    assert_eq!(request_status(router.as_ref()).await, 200);

    engine.kill().await;
    common::wait_until("the worker's demotion", RECOVERY_BOUND, || {
        worker.status() != WorkerStatus::Ready
    })
    .await;
    let restarted = Instant::now();
    let engine = MockEngine::start(&address);

    // Measure the gap between the last two passes to exclude earlier stalls or missed probes.
    // A probe records contact before promotion. Read status first so observing Ready orders
    // the contact read after the promoting pass.
    let mut passes: Vec<Duration> = Vec::new();
    common::wait_until("the worker's promotion", RECOVERY_BOUND, || {
        assert!(
            restarted.elapsed() < RECOVERY_BOUND,
            "no promotion within {RECOVERY_BOUND:?} of the restart (worker {:?}): {passes:?}",
            worker.status()
        );
        let ready = worker.status() == WorkerStatus::Ready;
        // A pause between clock reads can make the pass look early by the length of the
        // pause. Discard samples spanning more than a tenth of the timeout.
        let from = restarted.elapsed();
        let age = worker
            .runtime_state()
            .expect("a gateway worker keeps its state")
            .contact_age();
        if restarted.elapsed() - from > PROBE_TIMEOUT / 10 {
            return false;
        }
        // Contacts before the restart belong to the previous engine. The clocks round
        // differently, so treat readings within a fifth of a timeout as the same pass
        // and keep the later estimate.
        if let Some(at) = from.checked_sub(age) {
            match passes.last_mut() {
                Some(last) if at < *last + PROBE_TIMEOUT / 5 => *last = (*last).max(at),
                _ => passes.push(at),
            }
        }
        ready
    })
    .await;
    assert_eq!(request_status(router.as_ref()).await, 200);

    let &[.., before, promoting] = passes.as_slice() else {
        panic!("the promotion took one read, not the threshold's two: {passes:?}")
    };
    assert!(
        promoting >= INTERVAL - Duration::from_millis(500),
        "the first passing probe is the scheduled one, an interval after the probe that demoted \
         the worker, so the promotion comes no sooner than that: {passes:?}"
    );
    let gap = promoting - before;
    assert!(
        gap >= PROBE_TIMEOUT / 2,
        "two passing probes closer than the probe timeout: something other than the probes \
         contacts the worker: {passes:?}"
    );
    assert!(
        gap < PROBE_TIMEOUT + Duration::from_secs(1),
        "the promoting read follows the passing read before it a probe timeout later, not an \
         interval later: {passes:?}"
    );

    engine.kill().await;
    manager.shutdown().await;
}

/// Simulate death during a call by sending an empty HTTP/2 SETTINGS frame, reading the
/// request and trying to reset the socket with zero linger before any gRPC reply.
struct ResettingPeer {
    served: JoinHandle<()>,
    connections: Arc<AtomicUsize>,
}

impl ResettingPeer {
    #[expect(
        clippy::disallowed_methods,
        reason = "test helper: the peer's accept loop is aborted by the test before it returns"
    )]
    fn start(address: &RefusedAddress) -> Self {
        let listener = address.listen_shared();
        let connections = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&connections);
        let served = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                counted.fetch_add(1, Ordering::SeqCst);
                if stream
                    .write_all(&[0, 0, 0, 0x4, 0, 0, 0, 0, 0])
                    .await
                    .is_err()
                {
                    continue;
                }
                read_the_request(&mut stream).await;
                let _ = stream.set_zero_linger();
                drop(stream);
            }
        });
        Self {
            served,
            connections,
        }
    }

    fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    fn stop(self) {
        self.served.abort();
    }
}

/// After the 24-byte preface, each 9-byte frame header holds a 24-bit length, type, flags
/// and stream ID. Stop at a complete DATA or HEADERS frame with END_STREAM, EOF or a read error.
async fn read_the_request(stream: &mut TcpStream) {
    const PREFACE: usize = 24;
    const DATA: u8 = 0x0;
    const HEADERS: u8 = 0x1;
    const END_STREAM: u8 = 0x1;
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => return,
            Ok(read) => bytes.extend_from_slice(&chunk[..read]),
        }
        let mut at = PREFACE;
        while bytes.len() >= at + 9 {
            let length = usize::from(bytes[at]) << 16
                | usize::from(bytes[at + 1]) << 8
                | usize::from(bytes[at + 2]);
            let (kind, flags) = (bytes[at + 3], bytes[at + 4]);
            if bytes.len() < at + 9 + length {
                break;
            }
            if matches!(kind, DATA | HEADERS) && flags & END_STREAM != 0 {
                return;
            }
            at += 9 + length;
        }
    }
}

/// A reset during a call gets 502 even on the last attempt, like other transport failures.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transport_reset_on_the_last_attempt_is_answered_like_the_attempts_before_it() {
    const ATTEMPTS: u32 = 3;
    let address = RefusedAddress::reserve_shared();
    let port = address.port();
    let engine = MockEngine::start(&address);
    // The breaker outlasts the attempts: every one of them reaches the worker.
    let (router, worker, mut manager) = build_router(
        port,
        ATTEMPTS + 1,
        Some(RetryConfig {
            max_retries: ATTEMPTS,
            initial_backoff_ms: 10,
            max_backoff_ms: 20,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        }),
    )
    .await;
    common::wait_until("the worker's first promotion", RECOVERY_BOUND, || {
        worker.status() == WorkerStatus::Ready
    })
    .await;
    assert_eq!(request_status(router.as_ref()).await, 200);
    // Stop probes to keep the worker routable and count only the request's connections.
    manager.shutdown().await;

    engine.kill().await;
    let peer = ResettingPeer::start(&address);
    let response = request(router.as_ref()).await;
    let status = response.status().as_u16();
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("the error body");
    let body = String::from_utf8_lossy(&body);
    let connections = peer.connections();
    peer.stop();

    // Tonic reports this reset as `Unknown` ("transport error"). A 500 would imply a worker reply.
    assert!(
        body.contains("transport error"),
        "the attempts were lost to the socket under the call: {status} {body}"
    );
    assert_eq!(
        connections, ATTEMPTS as usize,
        "one connection per attempt, each reset: {status} {body}"
    );
    assert_eq!(status, 502, "{body}");
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "{ATTEMPTS} transport failures under a threshold of {}",
        ATTEMPTS + 1
    );
}
