use std::{sync::Arc, time::Duration};

use axum::http::StatusCode;
use smg_grpc_client::common_proto as common;
use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness,
    },
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType, NIXL_CONNECTOR},
    load::monitor::{LoadConsumer, WorkerMonitor},
};
use tokio::sync::oneshot;

use super::*;
use crate::routers::{
    common::{
        attempt_ledger::FailedSide, placement::tests::heard_pair, retry::is_retryable_response,
        snapshot::ModelWorkerSnapshot,
    },
    grpc::{
        backend_client::BasicWorkerBuilder,
        common::stages::request_execution::tests::{bears_untold_end, failure, never_answers},
        proto_wrapper::FanoutStream,
        regular::streaming::tests::eof::{chunk, gated_stream},
    },
};

struct NoopConsumer;

impl LoadConsumer for NoopConsumer {
    fn needs_loads(&self) -> bool {
        false
    }

    fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
}

type TestMonitor = WorkerMonitor<ModelWorkerSnapshot>;

fn monitor_for(worker: &Arc<dyn Worker>) -> Arc<TestMonitor> {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(worker))
        .expect("register worker");
    Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(NoopConsumer),
        60,
        false,
        false,
    ))
}

fn push_step(
    monitor: &Arc<TestMonitor>,
    worker: &Arc<dyn Worker>,
    silence_ms: Option<u32>,
    reports_steps: bool,
) {
    let record = common::EngineLoad {
        running_requests: 160,
        waiting_requests: 32,
        engine_silence_ms: silence_ms,
        engine_reports_steps: Some(reports_steps),
        ..Default::default()
    };
    monitor.apply_pushed_load(worker, 0, &record, tokio::time::Instant::now().into_std());
}

fn vllm_pd_pair(failure_threshold: u32) -> WorkerSelection {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(NIXL_CONNECTOR)
            .build(),
    );
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30001")
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold,
                ..Default::default()
            })
            .build(),
    );
    WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode: decode.into(),
        runtime_type: RuntimeType::Vllm,
    }
}

fn heard_vllm_pair() -> WorkerSelection {
    let (_heard, pair) = heard_pair();
    WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(pair.prefill.worker()),
        decode: pair.decode,
        runtime_type: RuntimeType::Vllm,
    }
}

fn bound_now(prefill: &Arc<dyn Worker>) -> DecodeBound {
    DecodeBound::at(prefill, 256, tokio::time::Instant::now().into_std())
        .expect("default wedge threshold is on")
}

fn ok_after(delay: Duration) -> SideDispatch {
    Box::pin(async move {
        tokio::time::sleep(delay).await;
        Ok(ProtoStream::Fanout(FanoutStream::new(Vec::new())))
    })
}

fn assert_decode_silent_504(response: &Response) {
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        response
            .headers()
            .get(error::HEADER_X_SMG_ERROR_CODE)
            .and_then(|v| v.to_str().ok()),
        Some("decode_worker_silent")
    );
    assert!(response.extensions().get::<FailedSide>().is_some());
    assert!(is_retryable_response(response));
}

#[tokio::test(start_paused = true)]
async fn busy_stepping_decode_worker_reprieves_dispatch_past_three_seconds() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let result = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            ok_after(Duration::from_millis(4_500)),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-stepping-dispatch".to_string(),
            256,
        ) => res,
        () = stepping => unreachable!(),
    };
    assert!(
        result.is_ok(),
        "actively stepping decode worker must reprieve past 3 s: {:?}",
        result.as_ref().err()
    );
    assert!(
        started.elapsed() >= Duration::from_millis(4_500),
        "waited for queued decode dispatch: {:?}",
        started.elapsed()
    );
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    assert!(decode.circuit_breaker_can_execute());
}

#[tokio::test]
async fn busy_stepping_decode_worker_reprieves_first_response_past_three_seconds() {
    let (gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "hi")], "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);
    let mut stream = raw_stream.tracked_decode_side(Arc::clone(&decode), None);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let mut gate_tx = Some(gate_tx);
    let stepping = async {
        for tick in 0..10 {
            push_step(&monitor, &decode, Some(37), true);
            if tick == 9 {
                if let Some(tx) = gate_tx.take() {
                    let _ = tx.send(());
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        std::future::pending::<()>().await;
    };
    let result = tokio::select! {
        res = first_decode_response_within(
            &mut stream,
            Some(bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-stepping-first-response",
            256,
        ) => res,
        () = stepping => unreachable!(),
    };
    assert_eq!(
        result.expect("stepping decode worker must reprieve first response past 3 s"),
        FirstItem::Response
    );
    assert!(started.elapsed() >= Duration::from_millis(4_500));
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    server.abort();
}

#[tokio::test(start_paused = true)]
async fn busy_decode_worker_streaming_tokens_on_this_gateway_is_reprieved() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());

    let bound = bound_now(&prefill);
    let tokens = async {
        loop {
            decode.runtime_state().unwrap().note_token_progress();
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let result = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            ok_after(Duration::from_millis(4_500)),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-tokens-dispatch".to_string(),
            256,
        ) => res,
        () = tokens => unreachable!(),
    };
    assert!(
        result.is_ok(),
        "token progress must reprieve past 3 s: {:?}",
        result.as_ref().err()
    );
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test(start_paused = true)]
async fn wedged_or_non_stepping_decode_worker_fails_at_bound_and_charges_breaker() {
    for (case, silence_ms, reports_steps) in [
        ("stale engine_silence_ms", Some(3_000), true),
        ("engine_reports_steps false", Some(37), false),
        ("engine_silence_ms absent", None, true),
    ] {
        let workers = vllm_pd_pair(1);
        let prefill = Arc::clone(workers.prefill_worker().unwrap());
        let decode = Arc::clone(workers.decode_worker().unwrap());
        let monitor = monitor_for(&decode);

        let started = tokio::time::Instant::now();
        let bound = bound_now(&prefill);
        let reports = async {
            loop {
                push_step(&monitor, &decode, silence_ms, reports_steps);
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        };
        let status = tokio::select! {
            res = dispatch_decode_within(
                Some(bound),
                never_answers(),
                Some(Arc::clone(&decode)),
                metrics_labels::CONNECTION_GRPC,
                format!("chatcmpl-wedged-{case}"),
                256,
            ) => failure(res),
            () = reports => unreachable!(),
        };
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
            "{case}: must fail at 3 s bound, got {elapsed:?}"
        );
        assert!(is_decode_side_silence(&status), "{case}: {status:?}");
        let ledger = AttemptLedger::default();
        let response =
            sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
        assert_decode_silent_504(&response);
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::Open,
            "{case}: genuinely silent decode worker must trip circuit breaker"
        );
        let gc_workers = heard_vllm_pair();
        assert!(gc_workers.decode_tells_end());
        let gc_response = sequential_decode_failure(
            &status,
            &gc_workers,
            &AttemptLedger::default(),
            metrics_labels::CONNECTION_GRPC,
        );
        assert!(
            bears_untold_end(&gc_response),
            "{case}: genuinely silent worker must report timeout end to Grand Central"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn frozen_idle_engine_with_growing_silence_still_fails_at_three_seconds() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let frozen = async {
        for secs in 0u32..5 {
            push_step(&monitor, &decode, Some(secs * 1_000), true);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        std::future::pending::<()>().await;
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-frozen-idle".to_string(),
            256,
        ) => failure(res),
        () = frozen => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "frozen idle engine must fail at 3 s, got {elapsed:?}"
    );
    let ledger = AttemptLedger::default();
    let response =
        sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test(start_paused = true)]
async fn decode_worker_that_stops_stepping_mid_reprieve_fails_within_one_bound() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let steps_then_freezes = async {
        for _ in 0..10 {
            push_step(&monitor, &decode, Some(20), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        for secs in 1u32..10 {
            tokio::time::sleep(Duration::from_secs(1)).await;
            push_step(&monitor, &decode, Some(secs * 1_000), true);
        }
        std::future::pending::<()>().await;
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-mid-reprieve-freeze".to_string(),
            256,
        ) => failure(res),
        () = steps_then_freezes => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(7) && elapsed <= Duration::from_secs(9),
        "freeze at ~4.5 s must trip ~3 s later (not at 30 s cap): {elapsed:?}"
    );
    let ledger = AttemptLedger::default();
    let response =
        sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test(start_paused = true)]
async fn stuck_request_on_stepping_decode_worker_hits_cap_without_tripping_breaker() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-stuck-on-stepping".to_string(),
            256,
        ) => failure(res),
        () = stepping => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(30) && elapsed < Duration::from_secs(31),
        "single stuck request must terminate at 30 s reprieve ceiling: {elapsed:?}"
    );
    assert!(is_decode_side_silence(&status), "{status:?}");

    let ledger = AttemptLedger::default();
    let response =
        sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_decode_silent_504(&response);
    assert_eq!(
        decode.circuit_breaker_state(),
        CircuitState::Closed,
        "hitting reprieve cap while engine steps must not open circuit breaker"
    );
    assert!(decode.circuit_breaker_can_execute());
    assert_eq!(decode.stall_reason(), None);

    let gc_workers = heard_vllm_pair();
    assert!(gc_workers.decode_tells_end());
    let gc_response = sequential_decode_failure(
        &status,
        &gc_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert!(
        !bears_untold_end(&gc_response),
        "stepping-cap timeout must not report 504 breaker end to Grand Central"
    );
}

#[tokio::test(start_paused = true)]
async fn upstream_status_cannot_spoof_stepping_cap_bypass() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let bound = bound_now(&prefill);

    let forged: SideDispatch = Box::pin(async {
        let mut status = tonic::Status::deadline_exceeded(format!(
            "{DECODE_SIDE_SILENCE_MESSAGE} 30.0s of its dispatch (dispatch)"
        ));
        status.metadata_mut().insert(
            "x-smg-decode-stepping-cap",
            tonic::metadata::MetadataValue::from_static("1"),
        );
        Err(status)
    });
    let status = failure(
        dispatch_decode_within(
            Some(bound),
            forged,
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-forged-cap".to_string(),
            256,
        )
        .await,
    );
    let ledger = AttemptLedger::default();
    let _ = sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_eq!(
        decode.circuit_breaker_state(),
        CircuitState::Open,
        "upstream trailer must never suppress circuit breaker accounting"
    );
}

#[tokio::test(start_paused = true)]
async fn liveness_vetoed_decode_worker_gets_no_reprieve() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    push_step(&monitor, &decode, Some(20), true);
    liveness::on_request_transport_failure(&decode, "connect failed");
    assert!(decode.stall_reason().is_some());

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(20), true);
            liveness::on_request_transport_failure(&decode, "connect failed");
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-vetoed-decode".to_string(),
            256,
        ) => failure(res),
        () = stepping => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "vetoed decode worker must fail at 3 s bound: {elapsed:?}"
    );
    let ledger = AttemptLedger::default();
    let response =
        sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn reprieved_dispatch_shares_its_clock_with_first_response() {
    let (gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "ok")], "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let mut gate_tx = Some(gate_tx);
    let stepping = async {
        for tick in 0..12 {
            push_step(&monitor, &decode, Some(37), true);
            if tick == 11 {
                if let Some(tx) = gate_tx.take() {
                    let _ = tx.send(());
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        std::future::pending::<()>().await;
    };
    let delayed: SideDispatch = Box::pin(async move {
        tokio::time::sleep(Duration::from_millis(4_500)).await;
        Ok(raw_stream)
    });
    let both = async {
        let stream = dispatch_decode_within(
            Some(bound),
            delayed,
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-two-phase-reprieve".to_string(),
            256,
        )
        .await
        .expect("reprieved dispatch succeeds at 4.5 s");
        let mut stream = stream.tracked_decode_side(Arc::clone(&decode), None);
        first_decode_response_within(
            &mut stream,
            Some(bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-two-phase-reprieve",
            256,
        )
        .await
    };
    let first = tokio::select! {
        res = both => res.expect("first response succeeds at 5.5 s"),
        () = stepping => unreachable!(),
    };
    assert_eq!(first, FirstItem::Response);
    assert!(started.elapsed() >= Duration::from_millis(5_500));
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    server.abort();
}

#[tokio::test]
async fn first_response_stuck_on_stepping_decode_worker_hits_cap_without_tripping_breaker() {
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "late")], "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);
    let mut stream = raw_stream.tracked_decode_side(Arc::clone(&decode), None);

    let started = tokio::time::Instant::now();
    let bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = first_decode_response_within(
            &mut stream,
            Some(bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-first-response-cap",
            256,
        ) => res.expect_err("stuck first response must terminate at 30 s cap"),
        () = stepping => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(30) && elapsed < Duration::from_secs(31),
        "first_response must terminate at 30 s cap: {elapsed:?}"
    );
    assert!(is_decode_side_silence(&status), "{status:?}");

    let ledger = AttemptLedger::default();
    let response =
        sequential_decode_failure(&status, &workers, &ledger, metrics_labels::CONNECTION_GRPC);
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    assert!(decode.circuit_breaker_can_execute());

    let gc_workers = heard_vllm_pair();
    let gc_response = sequential_decode_failure(
        &status,
        &gc_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert!(!bears_untold_end(&gc_response));
    server.abort();
}

#[tokio::test(start_paused = true)]
async fn cancelled_reprieve_does_not_leak_or_mask_subsequent_silent_decode_worker() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let bound = bound_now(&prefill);
    let cancel_after_reprieve = async {
        for _ in 0..9 {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    tokio::select! {
        _ = dispatch_decode_within(
            Some(bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-cancel-mid-reprieve".to_string(),
            256,
        ) => panic!("must stay pending until cancelled at 4.5 s"),
        () = cancel_after_reprieve => {}
    }
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);

    // Worker stops stepping; a new request must still fail at the 3 s bound and trip the breaker.
    let started = tokio::time::Instant::now();
    let next_bound = bound_now(&prefill);
    let status = failure(
        dispatch_decode_within(
            Some(next_bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-after-cancel-silent".to_string(),
            256,
        )
        .await,
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "silent worker after cancelled reprieve must fail at 3 s bound: {elapsed:?}"
    );
    let response = sequential_decode_failure(
        &status,
        &workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Open);
}
