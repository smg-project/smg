use std::{
    fmt::Debug,
    io,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::StatusCode;
use futures::stream::{pending, Pending};
use metrics_exporter_prometheus::PrometheusBuilder;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
    Channel, NoopTraceInjector, VllmEngineClient,
};
use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness,
    },
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType, NIXL_CONNECTOR},
    load::monitor::{LoadConsumer, WorkerMonitor},
};
use tokio::{
    io::{duplex, DuplexStream},
    runtime::Builder as RuntimeBuilder,
    sync::{
        mpsc,
        oneshot::{self, error::TryRecvError},
        Notify,
    },
    task::JoinSet,
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{
    transport::Server, Request as TonicRequest, Response as TonicResponse, Status as TonicStatus,
};
use tracing::{
    field::{Field, Visit},
    Event, Level, Subscriber,
};
use tracing_subscriber::{layer::Context, Layer};

use super::*;
use crate::{
    observability::logging::test_support::test_subscriber,
    routers::{
        common::{
            attempt_ledger::FailedSide, placement::tests::heard_pair, retry::is_retryable_response,
            snapshot::ModelWorkerSnapshot,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::stages::request_execution::tests::{bears_untold_end, failure, never_answers},
            proto_wrapper::FanoutStream,
            regular::streaming::tests::eof::{chunk, complete, gated_stream, staged_stream},
        },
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
    push_step_with_waiting(monitor, worker, 32, silence_ms, reports_steps);
}

fn push_step_with_waiting(
    monitor: &Arc<TestMonitor>,
    worker: &Arc<dyn Worker>,
    waiting_requests: u32,
    silence_ms: Option<u32>,
    reports_steps: bool,
) {
    let record = common::EngineLoad {
        running_requests: 160,
        waiting_requests,
        dp_rank_count: Some(1),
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
    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let result = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            ok_after(Duration::from_millis(4_500)),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-stepping-dispatch".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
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
            Some(&mut bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-stepping-first-response",
            256,
            Charges::default(),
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

#[tokio::test]
async fn busy_decode_worker_streaming_tokens_on_this_gateway_is_reprieved() {
    let mut gates = Vec::new();
    let mut stages = Vec::new();
    for _ in 0..12 {
        let (tx, rx) = oneshot::channel();
        gates.push(tx);
        stages.push((Some(rx), vec![chunk(0, "tok")]));
    }
    let (raw_stream, server) = staged_stream(stages, "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let mut token_stream = raw_stream.tracked(Arc::clone(&decode), 0, true);

    let mut bound = bound_now(&prefill);
    let tokens = async {
        for tx in gates {
            let _ = tx.send(());
            let _ = token_stream.next().await;
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        std::future::pending::<()>().await;
    };
    let result = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            ok_after(Duration::from_millis(4_500)),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-busy-tokens-dispatch".to_string(),
            256,
            Charges::default(),
        ) => res,
        () = tokens => unreachable!(),
    };
    assert!(
        result.is_ok(),
        "genuine token output must reprieve past 3 s: {:?}",
        result.as_ref().err()
    );
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    server.abort();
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
        let mut bound = bound_now(&prefill);
        let reports = async {
            loop {
                push_step(&monitor, &decode, silence_ms, reports_steps);
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        };
        let status = tokio::select! {
            res = dispatch_decode_within(
                Some(&mut bound),
                never_answers(),
                Some(Arc::clone(&decode)),
                metrics_labels::CONNECTION_GRPC,
                format!("chatcmpl-wedged-{case}"),
                256,
                Charges::default(),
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
    let mut bound = bound_now(&prefill);
    let frozen = async {
        for secs in 0u32..5 {
            push_step(&monitor, &decode, Some(secs * 1_000), true);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        std::future::pending::<()>().await;
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-frozen-idle".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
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
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-mid-reprieve-freeze".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-stuck-on-stepping".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);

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
            Some(&mut bound),
            forged,
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-forged-cap".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(20), true);
            liveness::on_request_transport_failure(&decode, "connect failed");
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-vetoed-decode".to_string(),
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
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
            Some(&mut bound),
            delayed,
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-two-phase-reprieve".to_string(),
            256,
            Charges::default(),
        )
        .await
        .expect("reprieved dispatch succeeds at 4.5 s");
        assert!(
            bound.deadline > tokio::time::Instant::now().into_std(),
            "carried reprieve deadline stays ahead of first_response entry"
        );
        let mut stream = stream.tracked_decode_side(Arc::clone(&decode), None);
        first_decode_response_within(
            &mut stream,
            Some(&mut bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-two-phase-reprieve",
            256,
            Charges::default(),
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
    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = first_decode_response_within(
            &mut stream,
            Some(&mut bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-first-response-cap",
            256,
            Charges::default(),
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

    let mut bound = bound_now(&prefill);
    let cancel_after_reprieve = async {
        for _ in 0..9 {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    tokio::select! {
        _ = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-cancel-mid-reprieve".to_string(),
            256,
            Charges::default(),
        ) => panic!("must stay pending until cancelled at 4.5 s"),
        () = cancel_after_reprieve => {}
    }
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);

    // Worker stops stepping; a new request must still fail at the 3 s bound and trip the breaker.
    let started = tokio::time::Instant::now();
    let mut next_bound = bound_now(&prefill);
    let status = failure(
        dispatch_decode_within(
            Some(&mut next_bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-after-cancel-silent".to_string(),
            256,
            Charges::default(),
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

#[tokio::test(start_paused = true)]
async fn stuck_request_with_zero_running_requests_fails_at_bound_and_opens_breaker() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let mut bound = bound_now(&prefill);
    let idle_steps = async {
        loop {
            let record = common::EngineLoad {
                running_requests: 0,
                waiting_requests: 1,
                dp_rank_count: Some(1),
                engine_silence_ms: Some(37),
                engine_reports_steps: Some(true),
                ..Default::default()
            };
            monitor.apply_pushed_load(&decode, 0, &record, tokio::time::Instant::now().into_std());
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-zero-running-stuck".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = idle_steps => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "running_requests=0 with waiting_requests=1 must fail at 3 s bound: {elapsed:?}"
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

#[tokio::test(start_paused = true)]
async fn capped_silence_status_reports_actual_wait_and_initial_bound() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-capped-message".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = stepping => unreachable!(),
    };
    assert!(is_decode_side_silence(&status), "{status:?}");
    assert!(
        status.message().contains("30.0s") && status.message().contains("bound 3.0s"),
        "capped message must report actual wait and bound, got: {}",
        status.message()
    );
}

#[tokio::test(start_paused = true)]
async fn late_and_out_of_order_load_records_respect_age_and_monotonic_step_stamp() {
    let workers = vllm_pd_pair(1);
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);
    let bound = Duration::from_secs(3);
    let dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(bound).await;
    let now = tokio::time::Instant::now().into_std();

    let fresh = common::EngineLoad {
        running_requests: 160,
        waiting_requests: 32,
        dp_rank_count: Some(1),
        age_ms: 0,
        engine_silence_ms: Some(37),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    monitor.apply_pushed_load(&decode, 0, &fresh, now);
    assert!(matches!(
        liveness::decode_side_reprieve_at(&decode, bound, dispatched, now),
        liveness::DecodeSideReprieve::WithinBound(_)
    ));

    let older = common::EngineLoad {
        age_ms: 2_980,
        engine_silence_ms: Some(2_980),
        ..fresh.clone()
    };
    monitor.apply_pushed_load(&decode, 0, &older, now);
    assert!(
        matches!(
            liveness::decode_side_reprieve_at(&decode, bound, dispatched, now),
            liveness::DecodeSideReprieve::WithinBound(left) if left > Duration::from_secs(2)
        ),
        "older late-processed record must not move step stamp backwards"
    );

    let workers2 = vllm_pd_pair(1);
    let stale_decode = Arc::clone(workers2.decode_worker().unwrap());
    let stale_monitor = monitor_for(&stale_decode);
    let aged = common::EngineLoad {
        running_requests: 160,
        waiting_requests: 32,
        dp_rank_count: Some(1),
        age_ms: 2_985,
        engine_silence_ms: Some(37),
        engine_reports_steps: Some(true),
        ..Default::default()
    };
    stale_monitor.apply_pushed_load(&stale_decode, 0, &aged, now);
    assert_eq!(
        liveness::decode_side_reprieve_at(&stale_decode, bound, dispatched, now),
        liveness::DecodeSideReprieve::Silent,
        "late record age plus one-way margin past window must yield Silent"
    );
}

#[tokio::test(start_paused = true)]
async fn frozen_pinned_dp_rank_beside_stepping_sibling_fails_at_bound_and_opens_breaker() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(NIXL_CONNECTOR)
            .build(),
    );
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30001")
            .dp_config(0, 2)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&rank0).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let monitor = monitor_for(&rank0);

    let started = tokio::time::Instant::now();
    let mut bound = bound_now(&prefill);
    let frozen_rank0 = async {
        for secs in 0u32..6 {
            let record = common::EngineLoad {
                running_requests: 10,
                waiting_requests: 1,
                dp_rank_count: Some(2),
                dp_rank_mask: Some(0b11),
                age_ms: secs * 1_000,
                engine_silence_ms: Some(37),
                engine_reports_steps: Some(true),
                ..Default::default()
            };
            monitor.apply_pushed_load(&rank0, 0, &record, tokio::time::Instant::now().into_std());
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        std::future::pending::<()>().await;
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&rank0)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-frozen-dp-rank".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = frozen_rank0 => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "frozen pinned DP rank beside stepping sibling must fail at 3 s: {elapsed:?}"
    );
    let response = sequential_decode_failure(
        &status,
        &workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(rank0.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn synthesized_abort_completions_do_not_reprieve_concurrent_decode_wait() {
    let mut gates = Vec::new();
    let mut stages = Vec::new();
    for _ in 0..8 {
        let (tx, rx) = oneshot::channel();
        gates.push(tx);
        stages.push((Some(rx), vec![complete(0, "abort")]));
    }
    let (raw_stream, server) = staged_stream(stages, "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let mut abort_stream = raw_stream.tracked(Arc::clone(&decode), 0, true);

    let started = tokio::time::Instant::now();
    let mut bound = bound_now(&prefill);
    let aborts = async {
        for tx in gates {
            let _ = tx.send(());
            let _ = abort_stream.next().await;
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        std::future::pending::<()>().await;
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-abort-not-output".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = aborts => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "synthesized abort completions must not reprieve decode past 3 s: {elapsed:?}"
    );
    let response = sequential_decode_failure(
        &status,
        &workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Open);
    server.abort();
}

#[tokio::test]
async fn late_poll_dispatch_extension_carries_into_first_response_wait() {
    let (gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "ok")], "0").await;

    let workers = vllm_pd_pair(1);
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let now = Instant::now();
    let mut bound = DecodeBound {
        dispatched: now - Duration::from_secs(5),
        deadline: now - Duration::from_secs(2),
        bound: Duration::from_secs(3),
        capped: false,
    };
    let delayed: SideDispatch = Box::pin(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok(raw_stream)
    });
    let (first, ()) = tokio::join!(
        async {
            let stream = dispatch_decode_within(
                Some(&mut bound),
                delayed,
                Some(Arc::clone(&decode)),
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-late-poll-carry".to_string(),
                256,
                Charges::default(),
            )
            .await
            .expect("late-polled dispatch must get void_round extension");
            let mut stream = stream.tracked_decode_side(Arc::clone(&decode), None);
            first_decode_response_within(
                &mut stream,
                Some(&mut bound),
                Some(&decode),
                metrics_labels::CONNECTION_GRPC,
                "chatcmpl-late-poll-carry",
                256,
                Charges::default(),
            )
            .await
            .expect("first response within carried late-poll extension must succeed")
        },
        async {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let _ = gate_tx.send(());
        },
    );
    assert_eq!(first, FirstItem::Response);
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
    server.abort();
}

fn decode_worker_errors(rendered: &str) -> f64 {
    rendered
        .lines()
        .filter(|line| line.starts_with("smg_worker_errors_total{"))
        .filter(|line| line.contains("worker_type=\"decode\""))
        .filter_map(|line| line.rsplit(' ').next())
        .filter_map(|value| value.parse::<f64>().ok())
        .sum()
}

#[test]
fn late_dispatch_failure_after_stepping_cap_still_charges_breaker() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let retire_errors = Arc::new(AtomicUsize::new(0));
    let retire_error_ids = Arc::new(AtomicUsize::new(0));
    metrics::with_local_recorder(&recorder, || {
        let _subscriber = test_subscriber(RetireLogCount {
            level: Level::ERROR,
            message: "Abandoned PD side failed after its request had given up on it",
            count: Arc::clone(&retire_errors),
            matching_id: Arc::clone(&retire_error_ids),
            expected_id: "chatcmpl-late-internal-after-cap",
        });
        let rt = RuntimeBuilder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("runtime");
        rt.block_on(async {
            let workers = vllm_pd_pair(1);
            let prefill = Arc::clone(workers.prefill_worker().unwrap());
            let decode = Arc::clone(workers.decode_worker().unwrap());
            let monitor = monitor_for(&decode);
            let ledger = AttemptLedger::default();
            let (dispatch_tx, dispatch_rx) = oneshot::channel::<StreamResult>();
            let held: SideDispatch =
                Box::pin(
                    async move { dispatch_rx.await.expect("test sends late dispatch failure") },
                );

            let mut bound = bound_now(&prefill);
            let stepping = async {
                loop {
                    push_step(&monitor, &decode, Some(37), true);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            };
            let status = tokio::select! {
                res = dispatch_decode_within(
                    Some(&mut bound),
                    held,
                    Some(Arc::clone(&decode)),
                    metrics_labels::CONNECTION_GRPC,
                    "chatcmpl-late-internal-after-cap".to_string(),
                    256,
                    ledger.charges().clone(),
                ) => failure(res),
                () = stepping => unreachable!(),
            };
            let response = sequential_decode_failure(
                &status,
                &workers,
                &ledger,
                metrics_labels::CONNECTION_GRPC,
            );
            assert_decode_silent_504(&response);
            assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);

            assert!(
                dispatch_tx
                    .send(Err(tonic::Status::internal("kv pull failed")))
                    .is_ok(),
                "retired dispatch task is awaiting result"
            );
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            assert_eq!(
                decode.circuit_breaker_state(),
                CircuitState::Open,
                "real late INTERNAL failure after stepping cap must charge the breaker"
            );
            assert_eq!(
                retire_errors.load(Ordering::SeqCst),
                1,
                "late dispatch INTERNAL must log the retirement error"
            );
            assert_eq!(
                retire_error_ids.load(Ordering::SeqCst),
                1,
                "late dispatch INTERNAL error must carry the timed-out request_id"
            );
        });
    });
    let rendered = handle.render();
    assert_eq!(
        decode_worker_errors(&rendered),
        1.0,
        "capped dispatch plus late INTERNAL must count one worker error, not two:\n{rendered}"
    );
}

#[tokio::test]
async fn reprieved_dispatch_at_25s_and_held_first_response_cap_at_30s_total() {
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "late")], "0").await;

    tokio::time::pause();
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let started = tokio::time::Instant::now();
    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let delayed: SideDispatch = Box::pin(async move {
        tokio::time::sleep(Duration::from_secs(25)).await;
        Ok(raw_stream)
    });
    let both = async {
        let stream = dispatch_decode_within(
            Some(&mut bound),
            delayed,
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-shared-cap".to_string(),
            256,
            Charges::default(),
        )
        .await
        .expect("reprieved dispatch succeeds at 25 s");
        let mut stream = stream.tracked_decode_side(Arc::clone(&decode), None);
        first_decode_response_within(
            &mut stream,
            Some(&mut bound),
            Some(&decode),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-shared-cap",
            256,
            Charges::default(),
        )
        .await
    };
    let status = tokio::select! {
        res = both => res.expect_err("held first response must cap at 30 s total"),
        () = stepping => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(30) && elapsed < Duration::from_secs(31),
        "dispatch (25 s) plus held first_response must share the 30 s cap, got {elapsed:?}"
    );
    assert!(is_decode_side_silence(&status), "{status:?}");
    server.abort();
}

#[tokio::test(start_paused = true)]
async fn engine_stalled_flag_alone_blocks_reprieve_even_with_fresh_progress() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let act = decode.engine_activity().unwrap();
    let rt = decode.runtime_state().unwrap();
    let dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(3)).await;
    let now = tokio::time::Instant::now().into_std();
    act.note_decode_output_at(liveness::now_ms());
    assert_eq!(decode.stall_reason(), None);
    assert!(
        matches!(
            liveness::decode_side_reprieve_at(&decode, Duration::from_secs(3), dispatched, now),
            liveness::DecodeSideReprieve::WithinBound(_)
        ),
        "fresh output without engine_stalled must grant a reprieve"
    );
    rt.note_engine_stall(true);
    assert_eq!(decode.stall_reason(), None);
    assert_eq!(
        liveness::decode_side_reprieve_at(&decode, Duration::from_secs(3), dispatched, now),
        liveness::DecodeSideReprieve::Silent,
        "engine_stalled alone must veto reprieve at the same instant"
    );

    let started = tokio::time::Instant::now();
    let mut bound = bound_now(&prefill);
    let fresh = async {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            act.note_decode_output_at(liveness::now_ms());
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            never_answers(),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-engine-stalled-alone".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = fresh => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "engine_stalled alone must block reprieve at 3 s bound despite fresh output: {elapsed:?}"
    );
    assert!(is_decode_side_silence(&status), "{status:?}");
}

#[tokio::test(start_paused = true)]
async fn production_one_second_stepping_cadence_reprieves_past_five_seconds() {
    let workers = vllm_pd_pair(1);
    let prefill = Arc::clone(workers.prefill_worker().unwrap());
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let monitor = monitor_for(&decode);

    let mut bound = bound_now(&prefill);
    let stepping = async {
        loop {
            push_step(&monitor, &decode, Some(37), true);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    };
    let result = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut bound),
            ok_after(Duration::from_millis(6_500)),
            Some(Arc::clone(&decode)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-1s-cadence".to_string(),
            256,
            Charges::default(),
        ) => res,
        () = stepping => unreachable!(),
    };
    assert!(
        result.is_ok(),
        "1 s production stepping heartbeat cadence must reprieve past 5 s: {:?}",
        result.as_ref().err()
    );
    assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test(start_paused = true)]
async fn stepping_pinned_dp_rank_reprieves_while_unpinned_multi_rank_falls_back() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(NIXL_CONNECTOR)
            .build(),
    );
    let pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30001")
            .dp_config(0, 2)
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let pinned_monitor = monitor_for(&pinned);
    let mut pinned_bound = bound_now(&prefill);
    let pinned_steps = async {
        loop {
            let record = common::EngineLoad {
                running_requests: 10,
                waiting_requests: 1,
                dp_rank_count: Some(2),
                dp_rank_mask: Some(0b11),
                age_ms: 20,
                engine_silence_ms: Some(37),
                engine_reports_steps: Some(true),
                ..Default::default()
            };
            pinned_monitor.apply_pushed_load(
                &pinned,
                0,
                &record,
                tokio::time::Instant::now().into_std(),
            );
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    };
    let ok = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut pinned_bound),
            ok_after(Duration::from_millis(4_500)),
            Some(Arc::clone(&pinned)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-pinned-stepping".to_string(),
            256,
            Charges::default(),
        ) => res,
        () = pinned_steps => unreachable!(),
    };
    assert!(ok.is_ok(), "stepping pinned DP rank must reprieve");

    let unpinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-multi:30002")
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let unpinned_monitor = monitor_for(&unpinned);
    let started = tokio::time::Instant::now();
    let mut unpinned_bound = bound_now(&prefill);
    let unpinned_steps = async {
        loop {
            let record = common::EngineLoad {
                running_requests: 10,
                waiting_requests: 1,
                dp_rank_count: Some(2),
                dp_rank_mask: Some(0b11),
                age_ms: 20,
                engine_silence_ms: Some(37),
                engine_reports_steps: Some(true),
                ..Default::default()
            };
            unpinned_monitor.apply_pushed_load(
                &unpinned,
                1,
                &record,
                tokio::time::Instant::now().into_std(),
            );
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    };
    let status = tokio::select! {
        res = dispatch_decode_within(
            Some(&mut unpinned_bound),
            never_answers(),
            Some(Arc::clone(&unpinned)),
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-unpinned-multi".to_string(),
            256,
            Charges::default(),
        ) => failure(res),
        () = unpinned_steps => unreachable!(),
    };
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_secs(4),
        "unpinned multi-rank worker must not trust step records without rank pin: {elapsed:?}"
    );
    assert!(is_decode_side_silence(&status));
}

#[tokio::test]
async fn late_poll_near_cap_clamps_extension_and_keeps_first_response_capped() {
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![chunk(0, "late")], "0").await;

    let workers = vllm_pd_pair(1);
    let decode = Arc::clone(workers.decode_worker().unwrap());
    let now = tokio::time::Instant::now().into_std();
    decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(liveness::ms_at(now).saturating_sub(2_300));

    let dispatched = now - Duration::from_millis(29_800);
    let mut bound = DecodeBound {
        dispatched,
        deadline: dispatched + Duration::from_millis(28_800),
        bound: Duration::from_secs(3),
        capped: false,
    };
    let delayed: SideDispatch = Box::pin(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok(raw_stream)
    });
    let stream = dispatch_decode_within(
        Some(&mut bound),
        delayed,
        Some(Arc::clone(&decode)),
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-late-poll-cap-clamp".to_string(),
        256,
        Charges::default(),
    )
    .await
    .expect("headers arrive before the clamped 30 s cap");
    assert!(
        bound.deadline <= dispatched + Duration::from_secs(30),
        "late-poll extension must clamp to the 30 s reprieve cap"
    );
    let mut stream = stream.tracked_decode_side(Arc::clone(&decode), None);
    let status = first_decode_response_within(
        &mut stream,
        Some(&mut bound),
        Some(&decode),
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-late-poll-cap-clamp",
        256,
        Charges::default(),
    )
    .await
    .expect_err("held first response must finish at the 30 s cap");
    assert!(
        bound.capped,
        "clamped deadline must judge Capped before the 3 s progress window expires"
    );
    let response = sequential_decode_failure(
        &status,
        &workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(
        decode.circuit_breaker_state(),
        CircuitState::Closed,
        "clamped cap verdict must not falsely charge the breaker"
    );

    let now = tokio::time::Instant::now().into_std();
    let now_ms = liveness::ms_at(now);
    let at_cap_dispatched = now - Duration::from_millis(30_500);
    let late_cap_workers = vllm_pd_pair(1);
    let late_cap_decode = Arc::clone(late_cap_workers.decode_worker().unwrap());
    late_cap_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(now_ms.saturating_sub(3_200));
    let mut at_cap = DecodeBound {
        dispatched: at_cap_dispatched,
        deadline: at_cap_dispatched + Duration::from_secs(30),
        bound: Duration::from_secs(3),
        capped: false,
    };
    let mut voided = Duration::ZERO;
    assert_eq!(
        at_cap.next(&mut voided, &late_cap_decode, "chatcmpl-late-poll-at-cap"),
        None,
        "late poll at or past the 30 s cap must not extend past the cap"
    );
    assert!(
        at_cap.capped,
        "late cap poll with output 2.7 s before cap (3.2 s before now) must judge Capped"
    );

    let stale_cap_workers = vllm_pd_pair(1);
    let stale_cap_decode = Arc::clone(stale_cap_workers.decode_worker().unwrap());
    stale_cap_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(now_ms.saturating_sub(3_800));
    let mut stale_at_cap = DecodeBound {
        dispatched: at_cap_dispatched,
        deadline: at_cap_dispatched + Duration::from_secs(30),
        bound: Duration::from_secs(3),
        capped: false,
    };
    let mut stale_voided = Duration::ZERO;
    assert_eq!(
        stale_at_cap.next(
            &mut stale_voided,
            &stale_cap_decode,
            "chatcmpl-stale-poll-at-cap",
        ),
        None
    );
    assert!(
        !stale_at_cap.capped,
        "output already 3.3 s old at cap must stay Silent even on a late poll"
    );

    let post_cap_workers = vllm_pd_pair(1);
    let post_cap_decode = Arc::clone(post_cap_workers.decode_worker().unwrap());
    let post_cap_act = post_cap_decode.engine_activity().unwrap();
    let post_cap_dispatched = now - Duration::from_secs(35);
    post_cap_act.note_decode_output_at(now_ms.saturating_sub(9_000));
    post_cap_act.note_decode_output_at(now_ms.saturating_sub(4_000));
    let mut post_cap_stale = DecodeBound {
        dispatched: post_cap_dispatched,
        deadline: post_cap_dispatched + Duration::from_secs(30),
        bound: Duration::from_secs(3),
        capped: false,
    };
    let mut post_cap_voided = Duration::ZERO;
    assert_eq!(
        post_cap_stale.next(
            &mut post_cap_voided,
            &post_cap_decode,
            "chatcmpl-post-cap-stale",
        ),
        None
    );
    assert!(
        !post_cap_stale.capped,
        "outputs at 26 s and 31 s polled at 35 s must stay Silent, not rewind post-cap activity"
    );
    let post_cap_status = decode_side_silent(
        &post_cap_decode,
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-post-cap-stale",
        256,
        post_cap_stale,
        "first_response",
    );
    let post_cap_response = sequential_decode_failure(
        &post_cap_status,
        &post_cap_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&post_cap_response);
    assert_eq!(
        post_cap_decode.circuit_breaker_state(),
        CircuitState::Open,
        "silent post-cap timeout must still charge the decode circuit breaker"
    );
    server.abort();
}

#[derive(Clone)]
struct ArmedVllmStub {
    aborts: Arc<AtomicUsize>,
    abort_seen: Arc<Notify>,
}

fn unused_rpc<T>() -> Result<TonicResponse<T>, TonicStatus> {
    Err(TonicStatus::unimplemented("unused in decode reprieve test"))
}

#[tonic::async_trait]
impl VllmEngine for ArmedVllmStub {
    type GenerateStream = Pending<Result<vllm::GenerateResponse, TonicStatus>>;
    type GetTokenizerStream = Pending<Result<common::GetTokenizerChunk, TonicStatus>>;
    type SubscribeKvEventsStream = Pending<Result<common::KvEventBatch, TonicStatus>>;

    async fn generate(
        &self,
        _request: TonicRequest<vllm::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, TonicStatus> {
        Ok(TonicResponse::new(pending()))
    }

    async fn abort(
        &self,
        _request: TonicRequest<vllm::AbortRequest>,
    ) -> Result<TonicResponse<vllm::AbortResponse>, TonicStatus> {
        self.aborts.fetch_add(1, Ordering::SeqCst);
        self.abort_seen.notify_one();
        Ok(TonicResponse::new(vllm::AbortResponse::default()))
    }

    async fn embed(
        &self,
        _request: TonicRequest<vllm::EmbedRequest>,
    ) -> Result<TonicResponse<vllm::EmbedResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn health_check(
        &self,
        _request: TonicRequest<vllm::HealthCheckRequest>,
    ) -> Result<TonicResponse<vllm::HealthCheckResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<vllm::GetModelInfoRequest>,
    ) -> Result<TonicResponse<vllm::GetModelInfoResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<vllm::GetServerInfoRequest>,
    ) -> Result<TonicResponse<vllm::GetServerInfoResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<vllm::GetLoadsRequest>,
    ) -> Result<TonicResponse<vllm::GetLoadsResponse>, TonicStatus> {
        unused_rpc()
    }

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, TonicStatus> {
        unused_rpc()
    }

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, TonicStatus> {
        unused_rpc()
    }
}

struct RetireLogCount {
    level: Level,
    message: &'static str,
    count: Arc<AtomicUsize>,
    matching_id: Arc<AtomicUsize>,
    expected_id: &'static str,
}

impl<S: Subscriber> Layer<S> for RetireLogCount {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        if *event.metadata().level() != self.level {
            return;
        }
        struct LogMatch {
            message: &'static str,
            msg: bool,
            id: bool,
            expected_id: &'static str,
        }
        impl Visit for LogMatch {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "request_id" && value == self.expected_id {
                    self.id = true;
                }
            }

            fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
                if field.name() == "message" && format!("{value:?}").contains(self.message) {
                    self.msg = true;
                } else if field.name() == "request_id" && format!("{value:?}") == self.expected_id {
                    self.id = true;
                }
            }
        }
        let mut visit = LogMatch {
            message: self.message,
            msg: false,
            id: false,
            expected_id: self.expected_id,
        };
        event.record(&mut visit);
        if visit.msg {
            self.count.fetch_add(1, Ordering::SeqCst);
            if visit.id {
                self.matching_id.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

#[test]
fn late_first_response_failure_after_stepping_cap_charges_breaker_once() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let retire_errors = Arc::new(AtomicUsize::new(0));
    let retire_error_ids = Arc::new(AtomicUsize::new(0));
    metrics::with_local_recorder(&recorder, || {
        let _subscriber = test_subscriber(RetireLogCount {
            level: Level::ERROR,
            message: "Abandoned PD side failed after its request had given up on it",
            count: Arc::clone(&retire_errors),
            matching_id: Arc::clone(&retire_error_ids),
            expected_id: "chatcmpl-first-response-late-internal",
        });
        let rt = RuntimeBuilder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(async {
            let (gate_tx, gate_rx) = oneshot::channel();
            let (raw_stream, server) = gated_stream(vec![], gate_rx, vec![], "13").await;

            tokio::time::pause();
            let workers = vllm_pd_pair(1);
            let prefill = Arc::clone(workers.prefill_worker().unwrap());
            let decode = Arc::clone(workers.decode_worker().unwrap());
            let monitor = monitor_for(&decode);
            let ledger = AttemptLedger::default();

            let mut bound = bound_now(&prefill);
            let stepping = async {
                loop {
                    push_step_with_waiting(&monitor, &decode, 0, Some(37), true);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            };
            let mut stream = raw_stream
                .tracked(Arc::clone(&decode), 0, true)
                .defer_abort_until_first_item()
                .tracked_decode_side(Arc::clone(&decode), None);
            assert_eq!(
                decode.runtime_state().unwrap().tracked_load(),
                1,
                "ticketed streaming decode layer must register in tracked_load before the wait"
            );
            let status = tokio::select! {
                res = first_decode_response_within(
                    &mut stream,
                    Some(&mut bound),
                    Some(&decode),
                    metrics_labels::CONNECTION_GRPC,
                    "chatcmpl-first-response-late-internal",
                    256,
                    ledger.charges().clone(),
                ) => res.expect_err("first response must cap at 30 s"),
                () = stepping => unreachable!(),
            };
            assert!(bound.capped);
            assert_eq!(
                decode.runtime_state().unwrap().tracked_load(),
                0,
                "capped retired stream must drop TrackedStream progress ticket at retirement"
            );
            drop(stream);
            let response = sequential_decode_failure(
                &status,
                &workers,
                &ledger,
                metrics_labels::CONNECTION_GRPC,
            );
            assert_decode_silent_504(&response);
            assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);

            tokio::time::sleep(Duration::from_secs(29)).await;
            assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
            assert!(
                gate_tx.send(()).is_ok(),
                "retire task must still be waiting inside the 30 s grace window at 29 s"
            );
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                decode.circuit_breaker_state(),
                CircuitState::Open,
                "late INTERNAL arriving inside the 30 s grace must charge the breaker"
            );
            assert_eq!(
                retire_errors.load(Ordering::SeqCst),
                1,
                "late first-response INTERNAL must log the retirement error"
            );
            assert_eq!(
                retire_error_ids.load(Ordering::SeqCst),
                1,
                "late first-response INTERNAL error must carry the timed-out request_id"
            );
            server.abort();
        });
    });
    let rendered = handle.render();
    assert_eq!(
        decode_worker_errors(&rendered),
        1.0,
        "capped first-response plus late INTERNAL must count one worker error, not two:\n{rendered}"
    );
}

#[test]
fn capped_silent_first_response_aborts_once_after_single_grace_with_warning() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let grace_warns = Arc::new(AtomicUsize::new(0));
    let grace_warn_ids = Arc::new(AtomicUsize::new(0));
    let aborts = Arc::new(AtomicUsize::new(0));
    metrics::with_local_recorder(&recorder, || {
        let _subscriber = test_subscriber(RetireLogCount {
            level: Level::WARN,
            message: "Deferred abort for capped PD side timed out waiting for the first item",
            count: Arc::clone(&grace_warns),
            matching_id: Arc::clone(&grace_warn_ids),
            expected_id: "chatcmpl-armed-capped-silent",
        });
        let rt = RuntimeBuilder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("runtime");
        rt.block_on(async {
            let abort_seen = Arc::new(Notify::new());
            let stub = ArmedVllmStub {
                aborts: Arc::clone(&aborts),
                abort_seen: Arc::clone(&abort_seen),
            };
            let (tx, rx) = mpsc::unbounded_channel::<io::Result<DuplexStream>>();
            let mut server_tasks = JoinSet::new();
            server_tasks.spawn(async move {
                let _ = Server::builder()
                    .add_service(VllmEngineServer::new(stub))
                    .serve_with_incoming(UnboundedReceiverStream::new(rx))
                    .await;
            });
            let (client_io, server_io) = duplex(64 * 1024);
            tx.send(Ok(server_io)).expect("send duplex io");
            let channel = Channel::connect_io(client_io)
                .await
                .expect("connect duplex channel");
            let client = VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector));
            let armed = client
                .generate(vllm::GenerateRequest {
                    request_id: "chatcmpl-armed-capped-silent".to_string(),
                    ..Default::default()
                })
                .await
                .expect("armed generate stream");

            let workers = vllm_pd_pair(1);
            let prefill = Arc::clone(workers.prefill_worker().unwrap());
            let decode = Arc::clone(workers.decode_worker().unwrap());
            let monitor = monitor_for(&decode);
            let ledger = AttemptLedger::default();
            let mut bound = bound_now(&prefill);
            let stepping = async {
                loop {
                    push_step_with_waiting(&monitor, &decode, 0, Some(37), true);
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            };
            let mut stream = ProtoStream::Vllm(armed)
                .tracked(Arc::clone(&decode), 0, true)
                .defer_abort_until_first_item()
                .tracked_decode_side(Arc::clone(&decode), None);
            assert_eq!(decode.runtime_state().unwrap().tracked_load(), 1);
            let status = tokio::select! {
                res = first_decode_response_within(
                    &mut stream,
                    Some(&mut bound),
                    Some(&decode),
                    metrics_labels::CONNECTION_GRPC,
                    "chatcmpl-armed-capped-silent",
                    256,
                    ledger.charges().clone(),
                ) => res.expect_err("first response must cap at 30 s"),
                () = stepping => unreachable!(),
            };
            assert!(bound.capped);
            assert_eq!(decode.runtime_state().unwrap().tracked_load(), 0);
            drop(stream);
            let response = sequential_decode_failure(
                &status,
                &workers,
                &ledger,
                metrics_labels::CONNECTION_GRPC,
            );
            assert_decode_silent_504(&response);
            assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);

            let cap_at = tokio::time::Instant::now();
            tokio::time::sleep(Duration::from_secs(29)).await;
            assert_eq!(
                aborts.load(Ordering::SeqCst),
                0,
                "armed stream must not abort before the 30 s retirement grace expires"
            );
            assert_eq!(grace_warns.load(Ordering::SeqCst), 0);

            tokio::time::timeout(Duration::from_secs(2), abort_seen.notified())
                .await
                .expect("armed nonresponding stream must abort after one 30 s retirement window");
            let abort_after = cap_at.elapsed();
            assert!(
                abort_after >= Duration::from_secs(30) && abort_after < Duration::from_secs(32),
                "abort must fire after one 30 s retirement window, not two: {abort_after:?}"
            );
            assert_eq!(aborts.load(Ordering::SeqCst), 1);
            assert_eq!(
                grace_warns.load(Ordering::SeqCst),
                1,
                "silent capped retirement must emit an explicit grace-expiry warning"
            );
            assert_eq!(
                grace_warn_ids.load(Ordering::SeqCst),
                1,
                "grace-expiry warning must carry the timed-out request_id"
            );
            assert_eq!(
                decode.circuit_breaker_state(),
                CircuitState::Closed,
                "silent grace expiry must not charge the breaker"
            );

            tokio::time::sleep(Duration::from_secs(35)).await;
            assert_eq!(
                aborts.load(Ordering::SeqCst),
                1,
                "armed stream must abort exactly once"
            );
            assert_eq!(grace_warns.load(Ordering::SeqCst), 1);
            assert_eq!(decode.circuit_breaker_state(), CircuitState::Closed);
            server_tasks.abort_all();
        });
    });
    let rendered = handle.render();
    assert_eq!(
        decode_worker_errors(&rendered),
        1.0,
        "silent grace expiry must not increment decode worker errors again:\n{rendered}"
    );
}

#[test]
fn capped_first_response_late_chunk_and_clean_eof_leave_breaker_closed() {
    for (name, rest) in [
        ("late_chunk", vec![chunk(0, "late")]),
        ("clean_eof", vec![]),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let grace_warns = Arc::new(AtomicUsize::new(0));
        metrics::with_local_recorder(&recorder, || {
            let _subscriber = test_subscriber(RetireLogCount {
                level: Level::WARN,
                message: "Deferred abort for capped PD side timed out waiting for the first item",
                count: Arc::clone(&grace_warns),
                matching_id: Arc::new(AtomicUsize::new(0)),
                expected_id: name,
            });
            let rt = RuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            rt.block_on(async {
                let (gate_tx, gate_rx) = oneshot::channel();
                let (mut raw_stream, server) = gated_stream(vec![], gate_rx, rest, "0").await;
                let (released_tx, mut released_rx) = oneshot::channel::<()>();
                raw_stream.hold(Box::new(released_tx));

                tokio::time::pause();
                let workers = vllm_pd_pair(1);
                let prefill = Arc::clone(workers.prefill_worker().unwrap());
                let decode = Arc::clone(workers.decode_worker().unwrap());
                let monitor = monitor_for(&decode);
                let ledger = AttemptLedger::default();
                let mut bound = bound_now(&prefill);
                let stepping = async {
                    loop {
                        push_step_with_waiting(&monitor, &decode, 0, Some(37), true);
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                };
                let mut stream = raw_stream
                    .tracked(Arc::clone(&decode), 0, true)
                    .defer_abort_until_first_item()
                    .tracked_decode_side(Arc::clone(&decode), None);
                assert_eq!(decode.runtime_state().unwrap().tracked_load(), 1);
                let status = tokio::select! {
                    res = first_decode_response_within(
                        &mut stream,
                        Some(&mut bound),
                        Some(&decode),
                        metrics_labels::CONNECTION_GRPC,
                        name,
                        256,
                        ledger.charges().clone(),
                    ) => res.expect_err("first response must cap at 30 s"),
                    () = stepping => unreachable!(),
                };
                assert!(bound.capped);
                assert_eq!(decode.runtime_state().unwrap().tracked_load(), 0);
                drop(stream);
                let response = sequential_decode_failure(
                    &status,
                    &workers,
                    &ledger,
                    metrics_labels::CONNECTION_GRPC,
                );
                assert_decode_silent_504(&response);

                tokio::time::sleep(Duration::from_secs(29)).await;
                assert!(
                    matches!(released_rx.try_recv(), Err(TryRecvError::Empty)),
                    "{name}: retired stream must stay held until the late outcome arrives"
                );
                assert!(gate_tx.send(()).is_ok());
                assert!(
                    tokio::time::timeout(Duration::from_millis(500), &mut released_rx)
                        .await
                        .is_ok(),
                    "{name}: retire task must consume the late outcome and release the stream before grace expiry"
                );
                tokio::time::sleep(Duration::from_secs(2)).await;
                assert_eq!(
                    decode.circuit_breaker_state(),
                    CircuitState::Closed,
                    "{name}: non-error retired outcome must leave breaker Closed"
                );
                assert_eq!(
                    grace_warns.load(Ordering::SeqCst),
                    0,
                    "{name}: resolved stream must not log grace-expiry warning"
                );
                server.abort();
            });
        });
        let rendered = handle.render();
        assert_eq!(
            decode_worker_errors(&rendered),
            1.0,
            "{name}: non-error retired outcome must keep decode worker errors at 1.0:\n{rendered}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn late_cap_poll_mixed_signals_preserve_pre_cap_qualification() {
    let bound_dur = Duration::from_secs(3);

    let step_workers = vllm_pd_pair(1);
    let step_decode = Arc::clone(step_workers.decode_worker().unwrap());
    let step_monitor = monitor_for(&step_decode);
    let step_dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(29)).await;
    push_step(&step_monitor, &step_decode, Some(0), true);
    tokio::time::advance(Duration::from_secs(2)).await;
    step_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(liveness::now_ms());
    tokio::time::advance(Duration::from_secs(4)).await;
    let mut step_bound = DecodeBound {
        dispatched: step_dispatched,
        deadline: step_dispatched + Duration::from_secs(30),
        bound: bound_dur,
        capped: false,
    };
    let mut voided = Duration::ZERO;
    assert_eq!(
        step_bound.next(&mut voided, &step_decode, "chatcmpl-mixed-step-pre-cap"),
        None
    );
    assert!(
        step_bound.capped,
        "step at 29 s must remain Capped even after a stale post-cap token at 31 s polled at 35 s"
    );
    let status = decode_side_silent(
        &step_decode,
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-mixed-step-pre-cap",
        256,
        step_bound,
        "first_response",
    );
    let response = sequential_decode_failure(
        &status,
        &step_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(
        step_decode.circuit_breaker_state(),
        CircuitState::Closed,
        "mixed-signal pre-cap step verdict must not charge the decode breaker"
    );

    let token_workers = vllm_pd_pair(1);
    let token_decode = Arc::clone(token_workers.decode_worker().unwrap());
    let token_monitor = monitor_for(&token_decode);
    let token_dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(29)).await;
    token_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(liveness::now_ms());
    tokio::time::advance(Duration::from_secs(2)).await;
    push_step(&token_monitor, &token_decode, Some(0), true);
    tokio::time::advance(Duration::from_secs(4)).await;
    let mut token_bound = DecodeBound {
        dispatched: token_dispatched,
        deadline: token_dispatched + Duration::from_secs(30),
        bound: bound_dur,
        capped: false,
    };
    let mut token_voided = Duration::ZERO;
    assert_eq!(
        token_bound.next(
            &mut token_voided,
            &token_decode,
            "chatcmpl-mixed-token-pre-cap"
        ),
        None
    );
    assert!(
        token_bound.capped,
        "token at 29 s must remain Capped even after a stale post-cap step at 31 s polled at 35 s"
    );
    let status = decode_side_silent(
        &token_decode,
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-mixed-token-pre-cap",
        256,
        token_bound,
        "first_response",
    );
    let response = sequential_decode_failure(
        &status,
        &token_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(
        token_decode.circuit_breaker_state(),
        CircuitState::Closed,
        "mixed-signal pre-cap token verdict must not charge the decode breaker"
    );

    let stale_workers = vllm_pd_pair(1);
    let stale_decode = Arc::clone(stale_workers.decode_worker().unwrap());
    let stale_monitor = monitor_for(&stale_decode);
    let stale_dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(26)).await;
    push_step(&stale_monitor, &stale_decode, Some(0), true);
    tokio::time::advance(Duration::from_secs(5)).await;
    stale_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(liveness::now_ms());
    tokio::time::advance(Duration::from_secs(4)).await;
    let mut stale_bound = DecodeBound {
        dispatched: stale_dispatched,
        deadline: stale_dispatched + Duration::from_secs(30),
        bound: bound_dur,
        capped: false,
    };
    let mut stale_voided = Duration::ZERO;
    assert_eq!(
        stale_bound.next(
            &mut stale_voided,
            &stale_decode,
            "chatcmpl-mixed-both-stale"
        ),
        None
    );
    assert!(
        !stale_bound.capped,
        "stale pre-cap step (26 s) and stale post-cap token (31 s) polled at 35 s must stay Silent"
    );
    let status = decode_side_silent(
        &stale_decode,
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-mixed-both-stale",
        256,
        stale_bound,
        "first_response",
    );
    let response = sequential_decode_failure(
        &status,
        &stale_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(
        stale_decode.circuit_breaker_state(),
        CircuitState::Open,
        "mixed-signal timeout with both signals stale must open the decode breaker"
    );

    let fresh_after_workers = vllm_pd_pair(1);
    let fresh_after_decode = Arc::clone(fresh_after_workers.decode_worker().unwrap());
    let fresh_after_monitor = monitor_for(&fresh_after_decode);
    let fresh_after_dispatched = tokio::time::Instant::now().into_std();
    tokio::time::advance(Duration::from_secs(26)).await;
    push_step(&fresh_after_monitor, &fresh_after_decode, Some(0), true);
    tokio::time::advance(Duration::from_secs(8)).await;
    fresh_after_decode
        .engine_activity()
        .unwrap()
        .note_decode_output_at(liveness::now_ms());
    tokio::time::advance(Duration::from_secs(1)).await;
    let mut fresh_after_bound = DecodeBound {
        dispatched: fresh_after_dispatched,
        deadline: fresh_after_dispatched + Duration::from_secs(30),
        bound: bound_dur,
        capped: false,
    };
    let mut fresh_after_voided = Duration::ZERO;
    assert_eq!(
        fresh_after_bound.next(
            &mut fresh_after_voided,
            &fresh_after_decode,
            "chatcmpl-mixed-stale-step-fresh-token"
        ),
        None
    );
    assert!(
        fresh_after_bound.capped,
        "fresh post-cap token (34 s, 1 s old at 35 s) must stay Capped alongside a stale pre-cap step (26 s)"
    );
    let status = decode_side_silent(
        &fresh_after_decode,
        metrics_labels::CONNECTION_GRPC,
        "chatcmpl-mixed-stale-step-fresh-token",
        256,
        fresh_after_bound,
        "first_response",
    );
    let response = sequential_decode_failure(
        &status,
        &fresh_after_workers,
        &AttemptLedger::default(),
        metrics_labels::CONNECTION_GRPC,
    );
    assert_decode_silent_504(&response);
    assert_eq!(
        fresh_after_decode.circuit_breaker_state(),
        CircuitState::Closed,
        "fresh post-cap token alongside a stale pre-cap step must not charge the decode breaker"
    );
}

#[tokio::test(start_paused = true)]
async fn late_cap_poll_exact_cap_observation_survives_fractional_millisecond_delay() {
    let bound_dur = Duration::from_secs(3);
    let mut hit_5000ms_age = false;

    for phase in 0..2 {
        let workers = vllm_pd_pair(1);
        let decode = Arc::clone(workers.decode_worker().unwrap());
        let dispatched = tokio::time::Instant::now().into_std();
        tokio::time::advance(Duration::from_secs(30)).await;
        let cap_stamp = liveness::now_ms();
        decode
            .engine_activity()
            .unwrap()
            .note_decode_output_at(cap_stamp);
        tokio::time::advance(Duration::from_micros(5_000_500)).await;
        hit_5000ms_age |= liveness::now_ms() - cap_stamp == 5_000;

        let mut bound = DecodeBound {
            dispatched,
            deadline: dispatched + Duration::from_secs(30),
            bound: bound_dur,
            capped: false,
        };
        let mut voided = Duration::ZERO;
        assert_eq!(
            bound.next(&mut voided, &decode, "chatcmpl-fractional-cap-boundary"),
            None
        );
        assert!(
            bound.capped,
            "phase {phase}: observation at exact 30 s cap polled 5000.5 ms late must judge Capped"
        );
        let status = decode_side_silent(
            &decode,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-fractional-cap-boundary",
            256,
            bound,
            "first_response",
        );
        let response = sequential_decode_failure(
            &status,
            &workers,
            &AttemptLedger::default(),
            metrics_labels::CONNECTION_GRPC,
        );
        assert_decode_silent_504(&response);
        assert_eq!(
            decode.circuit_breaker_state(),
            CircuitState::Closed,
            "phase {phase}: exact-cap observation polled 5000.5 ms late must not charge the breaker"
        );
    }
    assert!(
        hit_5000ms_age,
        "two 5000.5 ms advances must cover the submillisecond phase with 5000 ms whole-ms age"
    );

    let mut post_hit_5000ms_age = false;
    for phase in 0..2 {
        let post_workers = vllm_pd_pair(1);
        let post_decode = Arc::clone(post_workers.decode_worker().unwrap());
        let post_dispatched = tokio::time::Instant::now().into_std();
        tokio::time::advance(Duration::from_millis(30_001)).await;
        let post_stamp = liveness::now_ms();
        post_decode
            .engine_activity()
            .unwrap()
            .note_decode_output_at(post_stamp);
        tokio::time::advance(Duration::from_micros(4_999_500)).await;
        post_hit_5000ms_age |= liveness::now_ms() - post_stamp == 5_000;
        let mut post_bound = DecodeBound {
            dispatched: post_dispatched,
            deadline: post_dispatched + Duration::from_secs(30),
            bound: bound_dur,
            capped: false,
        };
        let mut post_voided = Duration::ZERO;
        assert_eq!(
            post_bound.next(
                &mut post_voided,
                &post_decode,
                "chatcmpl-fractional-post-cap"
            ),
            None
        );
        assert!(
            !post_bound.capped,
            "phase {phase}: strictly post-cap observation (+1 ms) polled 5000.5 ms late must stay Silent"
        );
        let status = decode_side_silent(
            &post_decode,
            metrics_labels::CONNECTION_GRPC,
            "chatcmpl-fractional-post-cap",
            256,
            post_bound,
            "first_response",
        );
        let response = sequential_decode_failure(
            &status,
            &post_workers,
            &AttemptLedger::default(),
            metrics_labels::CONNECTION_GRPC,
        );
        assert_decode_silent_504(&response);
        assert_eq!(
            post_decode.circuit_breaker_state(),
            CircuitState::Open,
            "phase {phase}: strictly post-cap observation polled 5000.5 ms late must still open the decode breaker"
        );
    }
    assert!(
        post_hit_5000ms_age,
        "two +1 ms post-cap iterations must cover the submillisecond phase with 5000 ms whole-ms age"
    );
}
