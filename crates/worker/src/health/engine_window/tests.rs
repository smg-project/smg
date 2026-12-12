use super::*;
use crate::{
    connection::engine::{EngineConnectionCache, HealthAnswer},
    health::manager::{WorkerManager, WorkerManagerConfig},
    identity::{basic::BasicWorker, builder::BasicWorkerBuilder},
    load::monitor::poll_group_once_for_test,
    model_card::ModelCard,
    registry::event::WorkerEvent,
    settings::UnhealthyRemovalScope,
    test_support::{labels_of, LoadReaders, ScriptedAnswers, WorkerMonitor, WorkerRegistry},
    worker::{HealthCheckConfig, SchedulerLoadSnapshot, WorkerGroupKey, WorkerStatus, WorkerType},
};

fn worker(engine: ScriptedAnswers) -> BasicWorker {
    <BasicWorkerBuilder>::new("grpc://a:9000")
        .connection_mode(ConnectionMode::Grpc)
        .engine_connection(engine)
        .build()
}

#[tokio::test]
async fn a_poll_can_settle_all_the_rank_windows_only_after_every_rank_reports() {
    use tokio::{sync::OnceCell, time::Instant};

    let registry = Arc::new(WorkerRegistry::new());
    let slot = Arc::new(EngineConnectionCache::new(OnceCell::new()));
    let server = ScriptedAnswers::reporting(Ok(&[("max_running_requests", "16")]));
    assert!(slot.load_full().set(Arc::new(server)).is_ok());
    let mut ranks = Vec::new();
    for rank in 0..2 {
        let worker: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new("grpc://a:9000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready)
                .dp_config(rank, 2)
                .label("attn_dp_size", "2")
                .shared_engine_connection(Arc::clone(&slot))
                .build(),
        );
        registry.register(Arc::clone(&worker)).expect("registered");
        let state = worker.runtime_state().expect("runtime");
        state.request_engine_window();
        after_probe(worker.as_ref(), worker.revision(), true).await;
        assert_eq!(worker.max_running_requests(), Some(8));
        ranks.push(worker);
    }
    let monitor = Arc::new(WorkerMonitor::new(
        registry,
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let group = WorkerGroupKey {
        model_id: "m".to_owned(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    for (second, expected) in [(0, [6, 8]), (3, [6, 3])] {
        let report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: [6, second]
                .into_iter()
                .zip(0..)
                .map(|(max_running_requests, dp_rank)| SchedulerLoadSnapshot {
                    dp_rank,
                    max_running_requests,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        slot.evict(&slot.load_full());
        let engine = ScriptedAnswers::answering_loads(report);
        assert!(slot.load_full().set(Arc::new(engine)).is_ok());
        poll_group_once_for_test(
            &monitor,
            &group,
            Duration::from_secs(1),
            Instant::now().into_std(),
        )
        .await;
        for (worker, count) in ranks.iter().zip(expected) {
            assert_eq!(worker.max_running_requests(), Some(count));
            let state = worker.runtime_state().expect("runtime");
            assert_eq!(
                state.window_read_due(worker.revision()).is_some(),
                second == 0
            );
        }
    }
}

#[tokio::test]
async fn the_first_poll_with_a_window_notifies_the_controller_even_without_a_server_route() {
    use tokio::{sync::OnceCell, time::Instant};

    let registry = Arc::new(WorkerRegistry::new());
    let slot = Arc::new(EngineConnectionCache::new(OnceCell::new()));
    let supply = |answer: ScriptedAnswers| {
        slot.evict(&slot.load_full());
        assert!(slot.load_full().set(Arc::new(answer)).is_ok());
    };
    supply(ScriptedAnswers::reporting(Err(Code::Unimplemented)));
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .shared_engine_connection(Arc::clone(&slot))
            .build(),
    );
    let id = registry.register(Arc::clone(&worker)).expect("registered");
    let state = worker.runtime_state().expect("runtime");
    state.request_engine_window();
    after_probe(worker.as_ref(), worker.revision(), true).await;
    assert_eq!(worker.running_window(), RunningWindow::Unreported);
    let mut signals = registry.take_connect_signal_receiver().expect("receiver");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let group = WorkerGroupKey {
        model_id: "m".to_owned(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    supply(ScriptedAnswers::answering_loads(WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 5,
            ..Default::default()
        }],
        ..Default::default()
    }));
    poll_group_once_for_test(
        &monitor,
        &group,
        Duration::from_secs(1),
        Instant::now().into_std(),
    )
    .await;
    assert_eq!(worker.max_running_requests(), Some(5));
    assert!(
        matches!(signals.try_recv(), Ok(WorkerSignal::WindowChanged(worker_id)) if worker_id == id)
    );
}

#[tokio::test]
async fn a_rank_report_before_the_handshake_cannot_settle_the_window() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 4)
            .label("attn_dp_size", "4")
            .engine_connection(ScriptedAnswers::reporting(Ok(&[(
                "max_running_requests",
                "16",
            )])))
            .build(),
    );
    registry.register(Arc::clone(&worker)).expect("worker");
    let state = worker.runtime_state().expect("runtime");
    state.request_engine_window();
    let report = WorkerLoadResponse {
        dp_rank_count: 4,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            max_running_requests: 16,
            ..Default::default()
        }],
        ..Default::default()
    };
    on_load_report(&registry, &worker, &state, &report, 0);
    assert_eq!(worker.max_running_requests(), Some(4));
    assert!(matches!(
        worker.running_window(),
        RunningWindow::Provisional(_)
    ));
    after_probe(worker.as_ref(), worker.revision(), true).await;
    assert_eq!(worker.max_running_requests(), Some(4));
    on_load_report(&registry, &worker, &state, &report, 0);
    assert!(state.window_read_due(worker.revision()).is_some());
    assert_eq!(worker.max_running_requests(), Some(4));
}

#[tokio::test]
async fn an_engine_without_server_info_still_needs_all_its_registered_ranks() {
    let registry = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels_of(&[("attn_dp_size", "2")]))
            .engine_connection(ScriptedAnswers::reporting(Err(Code::Unimplemented)))
            .build(),
    );
    registry.register(Arc::clone(&worker)).expect("worker");
    let state = worker.runtime_state().expect("runtime");
    state.request_engine_window();
    after_probe(worker.as_ref(), worker.revision(), true).await;
    assert!(state.window_read_due(worker.revision()).is_none());
    let mut report = WorkerLoadResponse::default();
    for (dp_rank, max_running_requests, expected) in [(0, 8, 16), (1, 4, 8)] {
        report.dp_rank_count += 1;
        report.loads.push(SchedulerLoadSnapshot {
            dp_rank,
            max_running_requests,
            ..Default::default()
        });
        on_load_report(&registry, &worker, &state, &report, 0);
        assert_eq!(worker.max_running_requests(), Some(expected));
        assert_eq!(state.awaiting_load_window().is_some(), dp_rank == 0);
    }
}

#[test]
fn a_single_push_cannot_settle_a_window_after_a_poll_named_two_ranks() {
    let registry = WorkerRegistry::new();
    let engine: Arc<dyn Worker> = Arc::new(worker(ScriptedAnswers::reporting(Ok(&[]))));
    registry.register(Arc::clone(&engine)).expect("worker");
    let state = engine.runtime_state().expect("runtime");
    let revision = engine.revision();
    let mut signals = registry.take_connect_signal_receiver().expect("receiver");
    state.request_engine_window();
    state.record_engine_window(
        revision,
        Some(RunningWindow::Unreported),
        1,
        WindowLabels::EMPTY,
    );
    let rank = |dp_rank, max_running_requests| SchedulerLoadSnapshot {
        dp_rank,
        max_running_requests,
        ..Default::default()
    };
    let mut report = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![rank(0, 8)],
        ..Default::default()
    };
    on_load_report(&registry, &engine, &state, &report, 0);
    report.dp_rank_count = 1;
    on_load_report(&registry, &engine, &state, &report, 0);
    assert!(matches!(
        engine.running_window(),
        RunningWindow::Provisional(_)
    ));
    report.dp_rank_count = 2;
    report.loads.push(rank(1, 4));
    on_load_report(&registry, &engine, &state, &report, 0);
    assert_eq!(engine.running_window(), RunningWindow::from(Some(4)));
    assert!(matches!(
        signals.try_recv(),
        Ok(WorkerSignal::WindowChanged(_))
    ));
    assert!(
        signals.try_recv().is_err(),
        "one notice covers both changes"
    );
}

#[test]
fn publishing_a_partial_count_cannot_overwrite_a_newer_load_report() {
    let registry = WorkerRegistry::new();
    let make = || -> Arc<dyn Worker> { Arc::new(worker(ScriptedAnswers::reporting(Ok(&[])))) };
    let old = make();
    let id = registry.register(Arc::clone(&old)).expect("worker");
    let state = old.runtime_state().expect("runtime");
    state.request_engine_window();
    let count = NonZeroU32::new(8).expect("positive");
    state.record_engine_window(
        old.revision(),
        Some(RunningWindow::Provisional(count)),
        2,
        WindowLabels::EMPTY,
    );
    let publishing: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .reported_window(Some(8))
            .build(),
    );
    let report = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: (0..2)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 4,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    on_load_report(&registry, &old, &state, &report, 0);
    assert!(registry.replace(&id, Arc::clone(&publishing)));
    assert_eq!(publishing.max_running_requests(), Some(4));
    assert_eq!(
        state.engine_window(publishing.revision()),
        Some(RunningWindow::from(Some(4)))
    );
    let replacement = make();
    replacement
        .runtime_state()
        .expect("runtime")
        .request_engine_window();
    assert!(registry.replace(&id, Arc::clone(&replacement)));
    assert_eq!(old.running_window(), RunningWindow::Unreported);
    assert!(state.window_read_due(replacement.revision()).is_some());
}

#[test]
fn a_report_cannot_cross_a_replacement_while_waiting_for_the_registry() {
    let registry = WorkerRegistry::new();
    let make = || -> Arc<dyn Worker> { Arc::new(worker(ScriptedAnswers::reporting(Ok(&[])))) };
    let old = make();
    let id = registry.register(Arc::clone(&old)).expect("registered");
    let state = old.runtime_state().expect("runtime");
    state.request_engine_window();
    let report = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 7,
            ..Default::default()
        }],
        ..Default::default()
    };
    let new = make();
    registry.with_another_write_before_the_lock(
        |registry| on_load_report(registry, &old, &state, &report, 0),
        |registry| assert!(registry.replace(&id, Arc::clone(&new))),
    );
    on_load_report(&registry, &old, &state, &report, 0);
    assert_eq!(new.running_window(), RunningWindow::Unreported);
    on_load_report(&registry, &new, &state, &report, 0);
    assert_eq!(new.max_running_requests(), Some(7));
}

#[tokio::test]
async fn the_first_positive_label_wins_for_registration_and_server_info() {
    for skipped in ["0", "unknown"] {
        let labels = [("max_num_seqs", skipped), ("max_running_requests", "7")];
        let registered = <BasicWorkerBuilder>::new("http://a:9000")
            .labels(labels_of(&labels))
            .build();
        let engine = worker(ScriptedAnswers::reporting(Ok(&labels)));
        let state = engine.runtime_state().expect("runtime");
        state.request_engine_window();
        after_probe(&engine, engine.revision(), true).await;
        assert_eq!(registered.max_running_requests(), Some(7));
        assert_eq!(engine.running_window(), registered.running_window());
    }
}

#[tokio::test]
async fn only_a_requested_read_uses_server_info_and_model_info_can_fail() {
    let engine = ScriptedAnswers::describing(
        Err(Code::Unavailable),
        Ok(&[("max_running_requests", "8"), ("max_num_seqs", "70000")]),
    );
    let worker = worker(engine);
    let runtime = worker.runtime_state().expect("worker runtime");
    let revision = worker.revision();
    after_probe(&worker, revision, false).await;
    after_probe(&worker, revision, true).await;
    assert_eq!(runtime.engine_window(revision), None);

    runtime.request_engine_window();
    after_probe(&worker, revision, true).await;
    assert_eq!(
        runtime.engine_window(revision),
        Some(RunningWindow::Reported(
            NonZeroU32::new(70_000).expect("nonzero")
        ))
    );
    assert!(runtime.window_read_due(revision).is_none());
    after_probe(&worker, revision, false).await;
    assert!(runtime.window_read_due(revision).is_some());
}

#[tokio::test]
async fn a_late_read_cannot_supply_the_replacements_window() {
    let engine = ScriptedAnswers::reporting(Ok(&[("max_running_requests", "8")]));
    let worker = worker(engine);
    let runtime = worker.runtime_state().expect("worker runtime");
    runtime.request_engine_window();
    let old = worker.revision();
    let current = runtime.bump_revision();
    after_probe(&worker, old, true).await;
    assert_eq!(runtime.engine_window(current), None);
    assert!(runtime.window_read_due(current).is_some());
    after_probe(&worker, current, true).await;
    after_probe(&worker, old, false).await;
    runtime.record_engine_window(
        old,
        Some(RunningWindow::from(Some(3))),
        1,
        WindowLabels::EMPTY,
    );
    assert!(!runtime.retry_engine_window(old));
    assert_eq!(
        runtime.engine_window(current),
        Some(RunningWindow::from(Some(8)))
    );
    assert!(runtime.window_read_due(runtime.bump_revision()).is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_probe_takes_the_current_worker_and_its_revision_under_one_lock() {
    use tokio::{runtime::Handle, time::timeout};

    let registry = Arc::new(WorkerRegistry::new());
    let engine = |window| {
        let answer = ScriptedAnswers::reporting(Ok(&[("max_num_seqs", window)]));
        answer.set_health(Ok(HealthAnswer {
            healthy: true,
            message: String::new(),
        }));
        Arc::new(
            <BasicWorkerBuilder>::new("grpc://a:9000")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    success_threshold: 1,
                    ..Default::default()
                })
                .engine_connection(answer)
                .build(),
        )
    };
    let first = engine("16");
    let runtime = first.runtime_state().expect("runtime");
    runtime.request_engine_window();
    let id = registry.register(first).expect("registered");
    let mut events = registry.subscribe_events();
    let handle = Handle::current();
    let config = WorkerManagerConfig {
        default_check_interval_secs: 60,
        remove_unhealthy: UnhealthyRemovalScope::Disabled,
    };
    let mut manager = registry.with_another_write_before_the_lock(
        |_| {
            let _entered = handle.enter();
            WorkerManager::start(Arc::clone(&registry), config, None)
        },
        |workers| {
            assert_eq!(runtime.engine_window(runtime.revision()), None);
            assert!(workers.replace(&id, engine("4")));
        },
    );
    assert!(matches!(
        events.try_recv(),
        Ok(WorkerEvent::Replaced { .. })
    ));
    let ready = timeout(Duration::from_secs(5), events.recv())
        .await
        .expect("probe completed");
    assert!(matches!(
        ready,
        Ok(WorkerEvent::StatusChanged {
            new_status: WorkerStatus::Ready,
            ..
        })
    ));
    assert_eq!(
        runtime.engine_window(runtime.revision()),
        Some(RunningWindow::from(Some(4)))
    );
    manager.shutdown().await;
}

#[tokio::test]
async fn only_an_unsupported_endpoint_stops_server_info_reads_without_a_window() {
    for (answer, expected) in [
        (Err(Code::Unavailable), None),
        (Ok(&[("max_running_requests", "unknown")][..]), None),
        (Ok(&[("max_num_seqs", "-2")][..]), None),
        (Err(Code::Unimplemented), Some(RunningWindow::Unreported)),
        (Ok(&[][..]), Some(RunningWindow::Unreported)),
        (
            Ok(&[("max_running_requests", "0")][..]),
            Some(RunningWindow::Unreported),
        ),
    ] {
        let unsupported = answer == Err(Code::Unimplemented);
        let worker = worker(ScriptedAnswers::reporting(answer));
        let runtime = worker.runtime_state().expect("worker runtime");
        runtime.request_engine_window();
        let revision = worker.revision();
        after_probe(&worker, revision, true).await;
        assert_eq!(runtime.engine_window(revision), expected);
        assert_eq!(runtime.window_read_due(revision).is_some(), !unsupported);
    }
}

#[tokio::test(start_paused = true)]
async fn a_retry_after_server_errors_takes_the_first_scheduler_window() {
    use tokio::{sync::OnceCell, time::advance};

    let slot = Arc::new(EngineConnectionCache::new(OnceCell::new()));
    let report = |labels: Result<&[(&str, &str)], Code>| {
        slot.evict(&slot.load_full());
        let answer = ScriptedAnswers::reporting(labels);
        assert!(slot.load_full().set(Arc::new(answer)).is_ok());
    };
    let worker = <BasicWorkerBuilder>::new("grpc://a:9000")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .shared_engine_connection(Arc::clone(&slot))
        .build();
    let runtime = worker.runtime_state().expect("runtime");
    let revision = worker.revision();
    runtime.request_engine_window();
    report(Err(Code::Unavailable));
    after_probe(&worker, revision, true).await;
    assert_eq!(runtime.engine_window(revision), None);
    after_probe(&worker, revision, true).await;
    assert!(runtime.window_read_due(revision).is_none());
    advance(Duration::from_secs(1)).await;
    report(Err(Code::Unavailable));
    after_probe(&worker, revision, true).await;
    advance(Duration::from_secs(1)).await;
    assert!(runtime.window_read_due(revision).is_none());
    report(Ok(&[("max_running_requests", "6")]));
    advance(Duration::from_secs(1)).await;
    after_probe(&worker, revision, true).await;
    assert_eq!(
        runtime.engine_window(revision),
        Some(RunningWindow::from(Some(6)))
    );
    assert!(runtime.window_read_due(revision).is_none());
}

#[tokio::test]
async fn a_retry_reads_the_legacy_http_route_and_recovery_refreshes_the_window() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{routing::get, Router};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("listen");
    let address = listener.local_addr().expect("engine address");
    let calls = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&calls);
    let info = get(move || {
        let call = count.fetch_add(1, Ordering::Relaxed);
        async move {
            match call {
                0 => (StatusCode::SERVICE_UNAVAILABLE, ""),
                1 => (StatusCode::OK, r#"{"max_running_requests":null}"#),
                2 => (StatusCode::OK, r#"{"max_running_requests":0}"#),
                3 => (
                    StatusCode::OK,
                    r#"{"max_num_seqs":"unknown","max_running_requests":"3"}"#,
                ),
                _ => (StatusCode::OK, r#"{"max_num_seqs":5}"#),
            }
        }
    });
    let app = Router::new().route("/get_server_info", info);
    let worker = <BasicWorkerBuilder>::new(format!("http://{address}"))
        .connection_mode(ConnectionMode::Http)
        .build();
    let runtime = worker.runtime_state().expect("worker runtime");
    runtime.request_engine_window();
    let revision = worker.revision();
    let checks = async {
        for (passed, window, reads) in [
            (true, None, 1),
            (true, Some(RunningWindow::Unreported), 2),
            (true, Some(RunningWindow::Unreported), 3),
            (true, Some(RunningWindow::from(Some(3))), 4),
            (true, Some(RunningWindow::from(Some(3))), 4),
            (false, None, 4),
            (true, Some(RunningWindow::from(Some(5))), 5),
            (true, Some(RunningWindow::from(Some(5))), 5),
        ] {
            after_probe(&worker, revision, passed).await;
            assert_eq!(runtime.engine_window(revision), window);
            assert_eq!(calls.load(Ordering::Relaxed), reads);
        }
    };
    tokio::select! {
        result = axum::serve(listener, app) => panic!("engine stopped early {result:?}"),
        () = checks => {}
    }
}

#[tokio::test]
async fn malformed_and_oversized_chunked_http_reports_are_failed_reads() {
    use std::convert::Infallible;

    use axum::{body::Body, routing::get, Router};
    use futures::{stream, StreamExt};
    use tokio::{net::TcpListener, time::timeout};

    for body in [
        r#"{"max_running_requests":"unknown"}"#.to_owned(),
        r#"{"max_num_seqs":{}}"#.to_owned(),
        r#"{"max_running_requests":-2}"#.to_owned(),
        format!(
            r#"{{"max_num_seqs":8,"padding":"{}"}}"#,
            "x".repeat(MAX_SERVER_INFO_BYTES)
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("listen");
        let address = listener.local_addr().expect("engine address");
        let oversized = body.len() > MAX_SERVER_INFO_BYTES;
        let info = get(move || async move {
            let chunks = stream::iter([Ok::<_, Infallible>(" ".to_owned()), Ok(body)]);
            if oversized {
                Body::from_stream(chunks.chain(stream::pending()))
            } else {
                Body::from_stream(chunks)
            }
        });
        let app = Router::new().route("/server_info", info);
        let worker = <BasicWorkerBuilder>::new(format!("http://{address}"))
            .connection_mode(ConnectionMode::Http)
            .build();
        let result = tokio::select! {
            result = axum::serve(listener, app) => panic!("engine stopped early {result:?}"),
            result = timeout(Duration::from_secs(5), read(&worker, WindowLabels::EMPTY)) => result,
        };
        let error = result
            .expect("reject oversized streams before EOF")
            .expect_err("the report cannot replace the window");
        if oversized {
            assert!(error.contains("exceeds"), "{error}");
        } else {
            assert!(error.starts_with("invalid "), "{error}");
        }
    }
}

#[tokio::test]
async fn a_rank_uses_the_registered_width_over_the_reported_width() {
    let width = [("attn_dp_size", "4")];
    for (registered, reported, expected) in [
        (&[][..], &width[..], 4),
        (&width, &[], 4),
        (&width, &[("attn_dp_size", "2")], 4),
        (&[("enable_dp_attention", "true")], &[], 4),
        (&[], &[], 16),
    ] {
        let mut labels = reported.to_vec();
        labels.push(("max_running_requests", "16"));
        let worker = <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 4)
            .labels(labels_of(registered))
            .engine_connection(ScriptedAnswers::reporting(Ok(&labels)))
            .build();
        assert_eq!(
            read(&worker, WindowLabels::EMPTY)
                .await
                .expect("server info")
                .answer
                .and_then(RunningWindow::count),
            Some(expected)
        );
    }
}

#[tokio::test]
async fn a_registered_attention_width_does_not_multiply_the_engines_rank_count() {
    let worker = <BasicWorkerBuilder>::new("grpc://a:9000")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 4)
        .labels(labels_of(&[("attn_dp_size", "4")]))
        .engine_connection(ScriptedAnswers::reporting(Ok(&[
            ("dp_size", "4"),
            ("max_running_requests", "16"),
        ])))
        .build();
    let info = read(&worker, WindowLabels::EMPTY)
        .await
        .expect("server info");
    assert_eq!(info.ranks, 4);
    assert_eq!(info.answer.and_then(RunningWindow::count), Some(4));
}

#[tokio::test]
async fn a_large_engine_splits_its_window_before_the_rank_limits_its_count() {
    let worker = <BasicWorkerBuilder>::new("grpc://a:9000")
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(0, 4)
        .engine_connection(ScriptedAnswers::reporting(Ok(&[
            ("attn_dp_size", "4"),
            ("max_num_seqs", "100000"),
        ])))
        .build();
    let state = worker.runtime_state().expect("runtime");
    state.request_engine_window();
    after_probe(&worker, worker.revision(), true).await;
    assert_eq!(worker.max_running_requests(), Some(25_000));
}

#[tokio::test]
async fn attention_ranks_report_either_the_handshake_window_or_their_own_shares() {
    for (rank, total, limits, expected) in [
        (None, "16", [16, 16, 16, 16], 16),
        (Some(1), "16", [16, 16, 16, 16], 4),
        (Some(1), "15", [15, 15, 15, 15], 3),
        (Some(1), "2", [2, 2, 2, 2], 1),
        (None, "16", [4, 2, 4, 4], 8),
        (Some(1), "16", [4, 2, 4, 4], 2),
    ] {
        let registry = WorkerRegistry::new();
        let engine = ScriptedAnswers::reporting(Ok(&[
            ("max_running_requests", total),
            ("attn_dp_size", "4"),
        ]));
        let mut builder = <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .engine_connection(engine);
        if let Some(rank) = rank {
            builder = builder.dp_config(rank, 4);
        }
        let worker: Arc<dyn Worker> = Arc::new(builder.build());
        registry.register(Arc::clone(&worker)).expect("worker");
        let state = worker.runtime_state().expect("runtime");
        state.request_engine_window();
        after_probe(worker.as_ref(), worker.revision(), true).await;
        let report = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: limits
                .into_iter()
                .enumerate()
                .map(|(rank, max_running_requests)| SchedulerLoadSnapshot {
                    dp_rank: i32::try_from(rank).expect("four ranks"),
                    max_running_requests,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        on_load_report(&registry, &worker, &state, &report, 0);
        assert_eq!(
            worker.max_running_requests(),
            Some(expected),
            "{rank:?} {limits:?}"
        );
    }
}

#[tokio::test]
async fn a_partial_server_response_keeps_the_units_of_the_previous_window() {
    use tokio::sync::OnceCell;

    let slot = Arc::new(EngineConnectionCache::new(OnceCell::new()));
    let supply = |answer: ScriptedAnswers| {
        slot.evict(&slot.load_full());
        assert!(slot.load_full().set(Arc::new(answer)).is_ok());
    };
    let worker = <BasicWorkerBuilder>::new("grpc://a:9000")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .dp_config(1, 4)
        .shared_engine_connection(Arc::clone(&slot))
        .build();
    let runtime = worker.runtime_state().expect("runtime");
    let revision = worker.revision();
    runtime.request_engine_window();
    supply(ScriptedAnswers::reporting(Ok(&[
        ("max_running_requests", "16"),
        ("attn_dp_size", "4"),
    ])));
    after_probe(&worker, revision, true).await;
    assert_eq!(worker.max_running_requests(), Some(4));

    supply(ScriptedAnswers::reporting(Ok(&[(
        "max_running_requests",
        "12",
    )])));
    after_probe(&worker, revision, true).await;
    assert_eq!(worker.max_running_requests(), Some(3));

    supply(ScriptedAnswers::reporting(Ok(&[])));
    after_probe(&worker, revision, true).await;
    assert_eq!(
        worker.running_window(),
        RunningWindow::Provisional(NonZeroU32::new(3).expect("positive"))
    );
    supply(ScriptedAnswers::answering_loads(WorkerLoadResponse {
        dp_rank_count: 4,
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 12,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }));
    after_probe(&worker, revision, true).await;
    assert_eq!(worker.running_window(), RunningWindow::from(Some(3)));
}

#[tokio::test]
async fn a_restored_or_partial_window_is_not_a_handshake_in_engine_units() {
    for ranked in [false, true] {
        for restored in [false, true] {
            let registry = WorkerRegistry::new();
            let mut builder = <BasicWorkerBuilder>::new("grpc://a:9000")
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(ScriptedAnswers::reporting(Ok(&[("attn_dp_size", "2")])));
            if ranked {
                builder = builder.dp_config(0, 2);
            }
            let previous = if ranked { 2 } else { 4 };
            let worker: Arc<dyn Worker> = Arc::new(
                builder
                    .reported_window(restored.then_some(previous))
                    .build(),
            );
            registry.register(Arc::clone(&worker)).expect("worker");
            let state = worker.runtime_state().expect("runtime");
            state.request_engine_window();
            after_probe(worker.as_ref(), worker.revision(), true).await;
            let report = |limits: &[i32]| WorkerLoadResponse {
                dp_rank_count: 2,
                loads: (0..)
                    .zip(limits)
                    .map(|(dp_rank, &max_running_requests)| SchedulerLoadSnapshot {
                        dp_rank,
                        max_running_requests,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            };
            if !restored {
                on_load_report(&registry, &worker, &state, &report(&[2]), 0);
            }
            assert_eq!(worker.running_window().count(), Some(previous));
            on_load_report(&registry, &worker, &state, &report(&[4, 4]), 0);
            assert_eq!(
                worker.max_running_requests(),
                Some(if ranked { 4 } else { 8 })
            );
        }
    }
}

#[tokio::test]
async fn trtllm_reports_each_ranks_window_in_its_loads() {
    let report = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: [3, 5]
            .into_iter()
            .enumerate()
            .map(|(rank, limit)| SchedulerLoadSnapshot {
                dp_rank: i32::try_from(rank).expect("two ranks"),
                max_running_requests: limit,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let check = |report, rank| {
        let mut builder = <BasicWorkerBuilder>::new("grpc://a:9000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Trtllm)
            .engine_connection(ScriptedAnswers::answering_loads(report));
        if let Some(rank) = rank {
            builder = builder.dp_config(rank, 3);
        }
        builder.build()
    };
    let count = async |report, rank| {
        read(&check(report, rank), WindowLabels::EMPTY)
            .await
            .expect("loads")
            .answer
            .and_then(RunningWindow::count)
    };
    assert_eq!(count(report.clone(), None).await, Some(8));
    assert_eq!(count(report.clone(), Some(1)).await, Some(5));
    assert_eq!(count(report.clone(), Some(2)).await, None);
    for limit in [-1, 0] {
        let mut pending = report.clone();
        pending.loads[0].max_running_requests = limit;
        assert_eq!(count(pending, None).await, None);
    }
    let mut partial = report;
    partial.dp_rank_count = 3;
    assert_eq!(count(partial, None).await, None);
}
