use std::{
    future::{poll_fn, Future},
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::StatusCode;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};
use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
use serde_json::json;
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{RuntimeType, Worker, WorkerType, NIXL_CONNECTOR},
    pd::pairing::{PdPairingMode, PAIRING_PROTOCOL_LABEL},
};

use super::{
    tests::{
        chat_through, create_test_pd_router, healthy_answer, spawn_held_stub, spawn_recording_stub,
        Shape,
    },
    *,
};
use crate::{
    config::types::RetryConfig,
    observability::metrics::metrics_labels,
    routers::{
        common::{
            pd_failure::PdSide,
            placement::tests::{engine_registry, hearing_pairs_on, stock_engine_on},
        },
        error::extract_error_code_from_response,
        grpc::{backend_client::BasicWorkerBuilder, utils::error_reason_for_response},
    },
    server::http_client_builder,
    tenant::TenantKey,
};

fn strict_router(max_retries: u32) -> PDRouter {
    let policy_registry = Arc::new(engine_registry().with_pd_pairing_mode(PdPairingMode::Strict));
    PDRouter {
        policy_registry,
        retry_config: RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        },
        ..create_test_pd_router()
    }
}

fn placing_strict_router(max_retries: u32) -> PDRouter {
    let router = strict_router(max_retries);
    stock_engine_on(&router.policy_registry, "round_robin");
    router
}

fn vllm_worker(url: &str, worker_type: WorkerType, protocol: &str) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .runtime_type(RuntimeType::Vllm)
        .kv_connector(NIXL_CONNECTOR)
        .label(PAIRING_PROTOCOL_LABEL, protocol)
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        })
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn served_beside<T>(
    served: impl Future<Output = Response>,
    meanwhile: impl Future<Output = T>,
) -> (Response, T) {
    const LIMIT: Duration = Duration::from_secs(10);
    tokio::pin!(served, meanwhile);
    let stepped = tokio::time::timeout(LIMIT, async {
        tokio::select! {
            biased;
            stepped = &mut meanwhile => stepped,
            response = &mut served => {
                panic!(
                    "answered {} before the coordination steps ended",
                    response.status()
                )
            }
        }
    })
    .await
    .expect("coordination steps timed out");
    let response = tokio::time::timeout(LIMIT, served)
        .await
        .expect("request timed out after coordination steps");
    (response, stepped)
}

async fn chat_with_content(router: &PDRouter, content: String) -> Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request = serde_json::from_value(json!({
        "model": "m",
        "stream": false,
        "messages": [{"role": "user", "content": content}],
    }))
    .expect("valid chat request");
    router
        .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
        .await
}

async fn counted_under<T>(recorder: &PrometheusRecorder, served: impl Future<Output = T>) -> T {
    let mut served = pin!(served);
    poll_fn(|context| {
        let poll = || Future::poll(served.as_mut(), context);
        metrics::with_local_recorder(recorder, poll)
    })
    .await
}

fn worker_error_metric<'a>(rendered: &'a str, error_type: &str) -> Option<&'a str> {
    let expected_error = format!("error_type=\"{error_type}\"");
    rendered.lines().find(|line| {
        line.starts_with("smg_worker_errors_total{")
            && line.contains("worker_type=\"decode\"")
            && line.contains("connection_mode=\"http\"")
            && line.contains(&expected_error)
    })
}

#[tokio::test]
async fn deregistered_and_replaced_decode_at_same_url_is_not_dispatched() {
    let prefill_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let (decode_url, decode_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

    let router = placing_strict_router(1);
    let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let meanwhile = async {
        prefill_stub.reached.notified().await;
        assert_eq!((prefill.load(), d1.load()), (1, 1));

        let removed = router.worker_registry.remove_by_url(&decode_url);
        assert!(removed.is_some());

        let d2 = vllm_worker(&decode_url, WorkerType::Decode, "v2");
        router.worker_registry.register(Arc::clone(&d2));

        let req_b = chat_through(&router, false).await;
        assert_eq!(req_b.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&req_b),
            "no_compatible_pd_pair"
        );

        prefill_stub.answers.notify_one();
        d2
    };

    let (response, d2) = served_beside(chat_through(&router, false), meanwhile).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(decode_sent.lock().expect("decode hits").len(), 0);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
    assert_eq!(prefill.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn deregistered_decode_releases_grand_central_booking_without_dispatching() {
    for later in [false, true] {
        let prefill_stub =
            spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let (decode_url, decode_sent) =
            spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

        let router = strict_router(1);
        let heard = hearing_pairs_on(&router.policy_registry, later);
        let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
        let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
        router.worker_registry.register(Arc::clone(&prefill));
        router.worker_registry.register(Arc::clone(&d1));

        let meanwhile = async {
            prefill_stub.reached.notified().await;
            assert_eq!((prefill.load(), d1.load()), (1, 1));

            router.worker_registry.remove_by_url(&decode_url);
            let d2 = vllm_worker(&decode_url, WorkerType::Decode, "v2");
            router.worker_registry.register(Arc::clone(&d2));

            prefill_stub.answers.notify_one();
            d2
        };

        let (response, d2) = served_beside(chat_through(&router, false), meanwhile).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "later={later}"
        );
        assert_eq!(
            extract_error_code_from_response(&response),
            "decode_worker_failed_to_start"
        );
        assert_eq!(decode_sent.lock().expect("decode hits").len(), 0);
        assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));

        let mut events = heard.lock().expect("stage heard").clone();
        events.sort();
        let expected: &[&str] = if later {
            &["completed Ok 200", "dispatched Prefill", "issued"]
        } else {
            &[
                "completed Ok 200",
                "dispatched Prefill",
                "issued",
                "issued",
                "released Abandoned",
            ]
        };
        assert_eq!(events, expected, "later={later}");
    }
}

#[tokio::test]
async fn in_place_replaced_decode_is_not_dispatched_and_does_not_trip_shared_breaker() {
    let prefill_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let (decode_url, decode_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

    let router = placing_strict_router(1);
    let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let meanwhile = async {
        prefill_stub.reached.notified().await;
        assert_eq!((prefill.load(), d1.load()), (1, 1));

        let d2 = vllm_worker(&decode_url, WorkerType::Decode, "v2");
        router.worker_registry.register_or_replace(Arc::clone(&d2));

        prefill_stub.answers.notify_one();
        d2
    };

    let (response, d2) = served_beside(chat_through(&router, false), meanwhile).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(decode_sent.lock().expect("decode hits").len(), 0);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn retried_sequential_pd_reselects_live_compatible_decode_after_replacement() {
    let prefill_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let (replaced_url, replaced_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;
    let (survivor_url, survivor_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

    let router = placing_strict_router(2);
    let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&replaced_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let meanwhile = async {
        prefill_stub.reached.notified().await;
        router.worker_registry.remove_by_url(&replaced_url);
        let d2 = vllm_worker(&replaced_url, WorkerType::Decode, "v2");
        let d3 = vllm_worker(&survivor_url, WorkerType::Decode, "v1");
        router.worker_registry.register(Arc::clone(&d2));
        router.worker_registry.register(Arc::clone(&d3));

        prefill_stub.answers.notify_one();
        prefill_stub.reached.notified().await;
        prefill_stub.answers.notify_one();
    };

    let (response, ()) = served_beside(chat_through(&router, false), meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(replaced_sent.lock().expect("replaced hits").len(), 0);
    assert_eq!(survivor_sent.lock().expect("survivor hits").len(), 1);
    assert_eq!((prefill.load(), d1.load()), (0, 0));
}

#[tokio::test]
async fn registered_and_draining_decode_still_succeeds_sequential_pd() {
    for drain_mid_prefill in [false, true] {
        let prefill_stub =
            spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
        let decode_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

        let router = placing_strict_router(1);
        let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
        let d1 = vllm_worker(&decode_stub.url, WorkerType::Decode, "v1");
        router.worker_registry.register(Arc::clone(&prefill));
        router.worker_registry.register(Arc::clone(&d1));

        let meanwhile = async {
            prefill_stub.reached.notified().await;
            if drain_mid_prefill {
                d1.set_status(WorkerStatus::Draining);
            }
            prefill_stub.answers.notify_one();
            decode_stub.reached.notified().await;
            decode_stub.answers.notify_one();
        };

        let (response, ()) = served_beside(chat_through(&router, false), meanwhile).await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "drain={drain_mid_prefill}"
        );
        assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 1);
        assert_eq!((prefill.load(), d1.load()), (0, 0));
    }
}

#[tokio::test]
async fn moved_decode_after_original_deregistration_still_succeeds() {
    let prefill_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let (decode_url, old_decode_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;
    let (live_url, live_decode_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

    let router = strict_router(1);
    let _heard = hearing_pairs_on(&router.policy_registry, true);
    let prefill = vllm_worker(&prefill_stub.url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let meanwhile = async {
        prefill_stub.reached.notified().await;
        assert_eq!((prefill.load(), d1.load()), (1, 1));

        let removed = router.worker_registry.remove_by_url(&decode_url);
        assert!(removed.is_some());
        let d_live = vllm_worker(&live_url, WorkerType::Decode, "v1");
        router.worker_registry.register(Arc::clone(&d_live));

        prefill_stub.answers.notify_one();
        d_live
    };

    let (response, d_live) = served_beside(chat_through(&router, false), meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(old_decode_sent.lock().expect("old decode hits").len(), 0);
    assert_eq!(live_decode_sent.lock().expect("live decode hits").len(), 1);
    assert_eq!((prefill.load(), d1.load(), d_live.load()), (0, 0, 0));
}

async fn read_http_request(stream: &mut tokio::net::TcpStream) {
    use tokio::io::AsyncReadExt;

    let mut data = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).await.expect("read request");
        if n == 0 {
            return;
        }
        data.extend_from_slice(&chunk[..n]);
        if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&data[..header_end]);
    let content_len = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while data.len() < header_end + content_len {
        let n = stream.read(&mut chunk).await.expect("read body");
        if n == 0 {
            break;
        }
        data.extend_from_slice(&chunk[..n]);
    }
}

#[tokio::test]
async fn stale_connection_retry_does_not_resend_to_replaced_decode() {
    use tokio::{io::AsyncWriteExt, net::TcpListener};

    let (prefill_url, _prefill_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let decode_url = format!("http://{}", listener.local_addr().expect("addr"));

    let router = strict_router(1);
    let heard = hearing_pairs_on(&router.policy_registry, false);
    let prefill = vllm_worker(&prefill_url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    let d2 = vllm_worker(&decode_url, WorkerType::Decode, "v2");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let registry = Arc::clone(&router.worker_registry);
    let replacement = Arc::clone(&d2);
    let replacement_hits = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&replacement_hits);
    let reply_body = healthy_answer(Shape::Sequential, PdSide::Decode);

    #[expect(
        clippy::disallowed_methods,
        reason = "local TCP stub closes the first decode socket after replacing the worker"
    )]
    let server = tokio::spawn(async move {
        if let Ok((mut first, _)) = listener.accept().await {
            read_http_request(&mut first).await;
            registry.register_or_replace(replacement);
            drop(first);
        }
        if let Ok((mut second, _)) = listener.accept().await {
            hits.fetch_add(1, Ordering::SeqCst);
            read_http_request(&mut second).await;
            let len = reply_body.len();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{reply_body}"
            );
            let _ = second.write_all(response.as_bytes()).await;
            let _ = second.shutdown().await;
        }
    });

    let response = tokio::time::timeout(Duration::from_secs(10), chat_through(&router, false))
        .await
        .expect("request timed out");
    server.abort();

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(
        error_reason_for_response(&response),
        metrics_labels::REASON_NO_AVAILABLE_WORKERS
    );
    assert_eq!(replacement_hits.load(Ordering::SeqCst), 0);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
    let events = heard.lock().expect("stage heard").clone();
    assert!(
        events.iter().any(|e| e == "completed ConnectFailed 503"),
        "expected decode RequestEnd 503 report: {events:?}"
    );
}

#[tokio::test]
async fn stale_connection_retry_resends_when_decode_stays_registered() {
    use tokio::{io::AsyncWriteExt, net::TcpListener};

    let (prefill_url, prefill_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let decode_url = format!("http://{}", listener.local_addr().expect("addr"));

    let router = placing_strict_router(1);
    let prefill = vllm_worker(&prefill_url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let decode_accepts = Arc::new(AtomicUsize::new(0));
    let accepts = Arc::clone(&decode_accepts);
    let reply_body = healthy_answer(Shape::Sequential, PdSide::Decode);

    #[expect(
        clippy::disallowed_methods,
        reason = "local TCP stub closes the first decode socket and answers on the resend"
    )]
    let server = tokio::spawn(async move {
        if let Ok((mut first, _)) = listener.accept().await {
            accepts.fetch_add(1, Ordering::SeqCst);
            read_http_request(&mut first).await;
            drop(first);
        }
        if let Ok((mut second, _)) = listener.accept().await {
            accepts.fetch_add(1, Ordering::SeqCst);
            read_http_request(&mut second).await;
            let len = reply_body.len();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n{reply_body}"
            );
            let _ = second.write_all(response.as_bytes()).await;
            let _ = second.shutdown().await;
        }
    });

    let response = tokio::time::timeout(Duration::from_secs(10), chat_through(&router, false))
        .await
        .expect("request timed out");
    server.abort();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_sent.lock().expect("prefill hits").len(), 1);
    assert_eq!(decode_accepts.load(Ordering::SeqCst), 2);
    assert_eq!((prefill.load(), d1.load()), (0, 0));
    assert_eq!(d1.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn stale_connection_retry_reports_502_and_charges_breaker_when_live_decode_drops_both() {
    use tokio::net::TcpListener;

    let (prefill_url, prefill_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let decode_url = format!("http://{}", listener.local_addr().expect("addr"));

    let router = strict_router(1);
    let heard = hearing_pairs_on(&router.policy_registry, false);
    let prefill = vllm_worker(&prefill_url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let decode_accepts = Arc::new(AtomicUsize::new(0));
    let accepts = Arc::clone(&decode_accepts);

    #[expect(
        clippy::disallowed_methods,
        reason = "local TCP stub closes both decode sockets while the worker stays registered"
    )]
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            if let Ok((mut stream, _)) = listener.accept().await {
                accepts.fetch_add(1, Ordering::SeqCst);
                read_http_request(&mut stream).await;
                drop(stream);
            }
        }
    });

    let response = tokio::time::timeout(Duration::from_secs(10), chat_through(&router, false))
        .await
        .expect("request timed out");
    server.abort();

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(prefill_sent.lock().expect("prefill hits").len(), 1);
    assert_eq!(decode_accepts.load(Ordering::SeqCst), 2);
    assert_eq!((prefill.load(), d1.load()), (0, 0));
    assert_eq!(d1.circuit_breaker_state(), CircuitState::Open);
    let events = heard.lock().expect("stage heard").clone();
    assert!(
        events.iter().any(|e| e == "completed ConnectFailed 502"),
        "expected decode RequestEnd 502 report: {events:?}"
    );
}

#[tokio::test]
async fn uncloneable_body_transport_error_on_replaced_decode_preserves_502_without_charging_breaker(
) {
    use tokio::net::TcpListener;

    let (prefill_url, _prefill_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let decode_url = format!("http://{}", listener.local_addr().expect("addr"));

    let router = strict_router(1);
    let heard = hearing_pairs_on(&router.policy_registry, false);
    let prefill = vllm_worker(&prefill_url, WorkerType::Prefill, "v1");
    let d1 = vllm_worker(&decode_url, WorkerType::Decode, "v1");
    let d2 = vllm_worker(&decode_url, WorkerType::Decode, "v2");
    router.worker_registry.register(Arc::clone(&prefill));
    router.worker_registry.register(Arc::clone(&d1));

    let registry = Arc::clone(&router.worker_registry);
    let replacement = Arc::clone(&d2);
    let replacement_hits = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&replacement_hits);

    #[expect(
        clippy::disallowed_methods,
        reason = "local TCP stub replaces the worker and closes the socket on a >= 1 MiB body"
    )]
    let server = tokio::spawn(async move {
        if let Ok((mut first, _)) = listener.accept().await {
            read_http_request(&mut first).await;
            registry.register_or_replace(replacement);
            drop(first);
        }
        if let Ok((mut second, _)) = listener.accept().await {
            hits.fetch_add(1, Ordering::SeqCst);
            read_http_request(&mut second).await;
            drop(second);
        }
    });

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let large_prompt = "a".repeat(1024 * 1024);
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        counted_under(&recorder, chat_with_content(&router, large_prompt)),
    )
    .await
    .expect("request timed out");
    server.abort();

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(replacement_hits.load(Ordering::SeqCst), 0);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
    assert!(router.worker_registry.is_current_handle(&d2));
    assert_eq!(d1.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
    let rendered = handle.render();
    let worker_errors = worker_error_metric(&rendered, metrics_labels::ERROR_BACKEND)
        .unwrap_or_else(|| panic!("expected decode 502 worker error metric:\n{rendered}"));
    assert!(worker_errors.ends_with(" 1"), "{worker_errors}");
    let events = heard.lock().expect("stage heard").clone();
    assert!(
        events.iter().any(|e| e == "completed ConnectFailed 502"),
        "expected decode RequestEnd 502 report: {events:?}"
    );
}

#[tokio::test]
async fn side_timed_out_without_ledger_still_records_worker_error_metric() {
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let worker = vllm_worker(&format!("http://{addr}"), WorkerType::Decode, "v1");
    let error = http_client_builder()
        .no_proxy()
        .timeout(Duration::from_millis(50))
        .build()
        .expect("client")
        .get(format!("http://{addr}/v1/chat/completions"))
        .send()
        .await
        .expect_err("expected request timeout");
    drop(listener);
    assert!(is_request_timeout(&error));

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let response = metrics::with_local_recorder(&recorder, || {
        PDRouter::side_failed_below_http(
            None,
            PdSide::Decode,
            SidePhase::Start,
            "decode request",
            worker.as_ref(),
            &error,
        )
    });

    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    let rendered = handle.render();
    let worker_errors = worker_error_metric(&rendered, metrics_labels::ERROR_TIMEOUT)
        .unwrap_or_else(|| panic!("expected decode 504 worker error metric:\n{rendered}"));
    assert!(worker_errors.ends_with(" 1"), "{worker_errors}");
}
