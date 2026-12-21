use std::{
    sync::{atomic::Ordering, Arc},
    time::Duration,
};

use axum::http::StatusCode;
use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{RuntimeType, Worker, WorkerType, NIXL_CONNECTOR},
    pd::pairing::{PdPairingMode, PAIRING_PROTOCOL_LABEL},
};

use super::{
    tests::{
        chat_through, create_test_pd_router, healthy_answer, served_beside, spawn_held_stub,
        spawn_recording_stub, Shape,
    },
    *,
};
use crate::{
    config::types::{PolicyConfig, RetryConfig},
    policies::PolicyRegistry,
    routers::{
        common::{pd_failure::PdSide, placement::tests::hearing_pairs_on},
        error::extract_error_code_from_response,
        grpc::backend_client::BasicWorkerBuilder,
    },
};

fn strict_router(max_retries: u32) -> PDRouter {
    let policy_registry = Arc::new(
        PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Strict),
    );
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

#[tokio::test]
async fn deregistered_and_replaced_decode_at_same_url_is_not_dispatched() {
    let prefill_stub = spawn_held_stub(healthy_answer(Shape::Sequential, PdSide::Prefill)).await;
    let (decode_url, decode_sent) =
        spawn_recording_stub(healthy_answer(Shape::Sequential, PdSide::Decode)).await;

    let router = strict_router(1);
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

    let router = strict_router(1);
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

    let router = strict_router(2);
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
        // On retry, prefill is hit a second time; let it finish immediately.
        loop {
            prefill_stub.reached.notified().await;
            prefill_stub.answers.notify_one();
        }
    };

    let served = chat_through(&router, false);
    let response = tokio::select! {
        response = served => response,
        () = meanwhile => unreachable!(),
    };
    assert_eq!(response.status(), StatusCode::OK);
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

        let router = strict_router(1);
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
