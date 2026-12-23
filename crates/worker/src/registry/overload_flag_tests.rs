use std::{any::Any, thread};

use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::{
    connection::engine::EngineConnection,
    health::resilience::ResolvedResilience,
    identity::{basic::BasicWorker, error::WorkerResult, metadata::WorkerMetadata},
    test_support::{ready_worker, BasicWorkerBuilder, WorkerRegistry},
};

/// Runs `step` on another thread, stops it on the worker's publish lock once `reached` is true, and
/// sets the worker overloaded there where the edge lock is free, else once `step` has ended.
/// Returns whether the set took.
fn set_overloaded_mid_step(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    reached: impl Fn() -> bool,
    step: impl FnOnce() + Send,
) -> bool {
    let runtime = worker
        .runtime_state()
        .expect("a basic worker keeps a runtime");
    thread::scope(|scope| {
        let publish = runtime.publish_lock();
        let stepping = scope.spawn(step);
        while !reached() && !stepping.is_finished() {
            thread::yield_now();
        }
        let edge_free = registry.overload_transitions.try_lock().is_some();
        if edge_free {
            let monitor = scope.spawn(|| registry.set_worker_overloaded(worker, true));
            while !worker.is_overloaded() && !monitor.is_finished() {
                thread::yield_now();
            }
            drop(publish);
            stepping.join().expect("the step ends");
            monitor.join().expect("the set ends")
        } else {
            drop(publish);
            stepping.join().expect("the step ends");
            registry.set_worker_overloaded(worker, true)
        }
    })
}

#[derive(Clone, Copy, Debug)]
enum Leaving {
    Replaced,
    Removed,
}

#[derive(Clone, Copy, Debug)]
enum VerdictArrives {
    Before,
    During,
    After,
}

#[test]
fn a_refresh_moves_only_the_overloaded_workers_changed_models() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _local = metrics::set_default_local_recorder(&recorder);
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://127.0.0.1:9721", "old");
    let other = ready_worker("http://127.0.0.1:9722", "new");
    let id = registry.register(Arc::clone(&worker)).expect("registers");
    registry.register(Arc::clone(&other)).expect("registers");
    let cards = |model| vec![ModelCard::new(model), ModelCard::new("shared")];
    let check = |counts: [usize; 3]| {
        let gauges = handle.render();
        for (model, count) in ["old", "shared", "new"].into_iter().zip(counts) {
            assert_eq!(registry.overloaded_worker_count(model), count, "{model}");
            let sample = format!("smg_workers_overloaded{{model=\"{model}\"}} {count}");
            assert!(gauges.lines().any(|line| line == sample), "{sample}");
        }
    };

    assert!(registry.refresh_models(&worker, cards("old")));
    assert!(registry.set_worker_overloaded(&worker, true));
    assert!(registry.set_worker_overloaded(&other, true));
    check([1, 1, 1]);
    assert!(registry.refresh_models(&worker, cards("new")));
    check([0, 1, 2]);
    assert!(!registry.refresh_models(&worker, cards("new")));
    assert_eq!(registry.overload_edges(), 2, "the flags did not change");
    assert!(registry.set_worker_overloaded(&worker, false));
    check([0, 0, 1]);

    assert!(registry.set_worker_overloaded(&worker, true));
    assert!(registry.refresh_models(&worker, cards("old")));
    check([1, 1, 1]);
    assert!(registry.remove(&id).is_some());
    check([0, 0, 1]);
    assert_eq!(registry.overload_edges(), 5);
    assert_eq!(registry.clear_all_overload_flags(), 1);
    check([0, 0, 0]);
}

#[test]
fn a_stale_refresh_cannot_move_the_replacements_overload_count() {
    let registry = WorkerRegistry::new();
    let built = BasicWorkerBuilder::new("http://127.0.0.1:9723")
        .model(ModelCard::new("old"))
        .build();
    // The clone shares the cards, so a late write could change the replacement.
    let old: Arc<dyn Worker> = Arc::new(built.clone());
    let worker: Arc<dyn Worker> = Arc::new(built);
    let id = registry.register(Arc::clone(&old)).expect("registers");
    assert!(registry.set_worker_overloaded(&old, true));
    let current = vec![ModelCard::new("current")];
    assert!(registry.refresh_models(&old, current.clone()));
    assert!(registry.replace(&id, Arc::clone(&worker)));
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("current"), 0);
    assert!(registry.set_worker_overloaded(&worker, true));
    assert!(!registry.refresh_models(&old, vec![ModelCard::new("stale")]));
    assert_eq!(worker.models(), current);
    assert_eq!(registry.overloaded_worker_count("current"), 1);
    assert_eq!(registry.overloaded_worker_count("stale"), 0);
    assert!(registry.remove(&id).is_some());
    assert_eq!(registry.overloaded_worker_count("current"), 0);
}

#[test]
fn a_verdict_lands_before_a_worker_leaves_or_not_at_all() {
    use Leaving::*;
    use VerdictArrives::*;
    let rows = [
        (Replaced, Before, true),
        (Replaced, During, false),
        (Replaced, After, false),
        (Removed, Before, true),
        (Removed, During, false),
        (Removed, After, false),
    ];
    for (port, (leaving, arrives, takes)) in (9701..).zip(rows) {
        let registry = WorkerRegistry::new();
        let url = format!("http://127.0.0.1:{port}");
        let worker = ready_worker(&url, "old");
        let id = registry.register(Arc::clone(&worker)).expect("registers");
        let replacement = ready_worker(&url, "new");
        let revision = worker.revision();
        let step = || match leaving {
            Replaced => assert!(registry.replace(&id, Arc::clone(&replacement))),
            Removed => assert!(registry.remove(&id).is_some()),
        };
        let reached = || match leaving {
            Replaced => worker.revision() != revision,
            Removed => worker.status() == WorkerStatus::NotReady,
        };

        let took = match arrives {
            Before => {
                let took = registry.set_worker_overloaded(&worker, true);
                step();
                took
            }
            During => set_overloaded_mid_step(&registry, &worker, reached, step),
            After => {
                step();
                registry.set_worker_overloaded(&worker, true)
            }
        };

        let row = format!("{leaving:?}, verdict {arrives:?}");
        assert_eq!(took, takes, "{row}");
        assert!(!worker.is_overloaded(), "{row}");
        assert!(!replacement.is_overloaded(), "{row}");
        assert_eq!(registry.overloaded_worker_count("old"), 0, "{row}");
        assert_eq!(registry.overloaded_worker_count("new"), 0, "{row}");
    }
}

#[test]
fn a_leave_lowers_the_flag_and_writes_the_entry_under_one_hold() {
    for (port, replaced) in (9711..).zip([true, false]) {
        let registry = WorkerRegistry::new();
        let url = format!("http://127.0.0.1:{port}");
        let worker = ready_worker(&url, "old");
        let id = registry.register(Arc::clone(&worker)).expect("registers");
        let replacement = ready_worker(&url, "new");
        let entering = replaced.then(|| Arc::clone(&replacement));
        assert!(registry.set_worker_overloaded(&worker, true));

        let mut seen_in_prepare = None;
        let (left, update) = registry.leave_with_flag_lowered(&id, Some(&worker), entering, || {
            seen_in_prepare = Some((
                registry.overload_transitions.try_lock().is_none(),
                worker.is_overloaded(),
            ));
        });
        drop(update);

        let row = format!("replaced: {replaced}");
        assert_eq!(seen_in_prepare, Some((true, false)), "{row}");
        assert!(
            left.is_some_and(|left| Arc::ptr_eq(&left, &worker)),
            "{row}"
        );
        assert!(!registry.is_current_handle(&worker), "{row}");
        assert_eq!(registry.is_current_handle(&replacement), replaced, "{row}");
        assert_eq!(registry.overloaded_worker_count("old"), 0, "{row}");
    }
}

#[test]
fn register_and_replace_install_entering_overload_under_lock() {
    use crate::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _local = metrics::set_default_local_recorder(&recorder);
    let registry = WorkerRegistry::new();

    let fresh = ready_worker("http://127.0.0.1:9731", "m");
    fresh.runtime_state().expect("runtime").set_overloaded(true);
    let fresh_id = registry.register(Arc::clone(&fresh)).expect("registers");
    assert_eq!(fresh.status(), WorkerStatus::Ready);
    assert!(fresh.is_overloaded());
    assert!(!fresh.is_available());
    assert_eq!(registry.overloaded_worker_count("m"), 1);
    assert_eq!(registry.overload_edges(), 1);
    let gauges = handle.render();
    assert!(
        gauges
            .lines()
            .any(|line| line == "smg_workers_overloaded{model=\"m\"} 1"),
        "{gauges}"
    );
    assert!(registry.remove(&fresh_id).is_some());
    assert_eq!(registry.overloaded_worker_count("m"), 0);
    assert_eq!(registry.overload_edges(), 2);

    let clear = ready_worker("http://127.0.0.1:9732", "old");
    registry.register(Arc::clone(&clear)).expect("registers");
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        clear.record_circuit_breaker_outcome(false);
    }
    assert_eq!(clear.circuit_breaker_state(), CircuitState::Open);

    let replacement = ready_worker("http://127.0.0.1:9732", "new");
    replacement
        .runtime_state()
        .expect("runtime")
        .set_overloaded(true);
    registry.register_or_replace(Arc::clone(&replacement));
    assert_eq!(replacement.status(), WorkerStatus::Ready);
    assert!(replacement.is_overloaded());
    assert!(!replacement.is_available());
    assert_eq!(replacement.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(registry.overloaded_worker_count("old"), 0);
    assert_eq!(registry.overloaded_worker_count("new"), 1);
    assert_eq!(registry.overload_edges(), 3);

    let carried = ready_worker("http://127.0.0.1:9732", "final");
    carried
        .runtime_state()
        .expect("runtime")
        .set_overloaded(true);
    registry.register_or_replace(Arc::clone(&carried));
    assert_eq!(carried.status(), WorkerStatus::Ready);
    assert!(carried.is_overloaded());
    assert_eq!(carried.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(registry.overloaded_worker_count("new"), 0);
    assert_eq!(registry.overloaded_worker_count("final"), 1);
    assert_eq!(registry.overload_edges(), 3, "carry adds no edge");
}

#[test]
fn register_replace_and_remove_do_not_call_worker_is_overloaded_without_runtime() {
    use std::sync::atomic::AtomicUsize;

    use crate::test_support::counting_overload_reads;

    let registry = WorkerRegistry::new();
    let reads = Arc::new(AtomicUsize::new(0));
    let wrap = |url: &str| counting_overload_reads(ready_worker(url, "m"), Arc::clone(&reads));

    let id = registry
        .register(wrap("http://127.0.0.1:9735"))
        .expect("registers");
    assert_eq!(reads.load(Ordering::Relaxed), 0, "register read veto");
    assert_eq!(registry.overloaded_worker_count("m"), 0);

    registry.register_or_replace(wrap("http://127.0.0.1:9735"));
    assert_eq!(reads.load(Ordering::Relaxed), 0, "replace read veto");
    assert_eq!(registry.overloaded_worker_count("m"), 0);

    assert!(registry.remove(&id).is_some());
    assert_eq!(reads.load(Ordering::Relaxed), 0, "remove read veto");
}

#[test]
fn leave_clears_recorded_overload_counts_when_setter_is_a_noop() {
    use crate::test_support::without_overload_setter;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _local = metrics::set_default_local_recorder(&recorder);
    let registry = WorkerRegistry::new();
    let check = |expected: usize| {
        assert_eq!(registry.overloaded_worker_count("m"), expected);
        assert_eq!(registry.model_overloaded.contains_key("m"), expected > 0);
        let sample = format!("smg_workers_overloaded{{model=\"m\"}} {expected}");
        assert!(
            handle.render().lines().any(|line| line == sample),
            "{sample}"
        );
    };
    let pre_seeded = |url: &str| {
        let worker = ready_worker(url, "m");
        worker
            .runtime_state()
            .expect("runtime")
            .set_overloaded(true);
        without_overload_setter(worker)
    };

    let id = registry
        .register(pre_seeded("http://127.0.0.1:9736"))
        .expect("registers");
    check(1);
    assert!(registry.remove(&id).is_some());
    check(0);

    registry
        .register(pre_seeded("http://127.0.0.1:9737"))
        .expect("registers");
    check(1);
    registry.register_or_replace(ready_worker("http://127.0.0.1:9737", "m"));
    check(0);

    let inner = ready_worker("http://127.0.0.1:9738", "m");
    inner.set_overloaded(true);
    let id = registry
        .register(without_overload_setter(Arc::clone(&inner)))
        .expect("registers");
    check(1);
    assert!(registry.replace(&id, Arc::clone(&inner)));
    assert!(inner.is_overloaded());
    assert!(!inner.is_available());
    check(1);
    assert!(registry.remove(&id).is_some());
    assert!(!inner.is_overloaded());
    check(0);
}

#[test]
fn engine_changing_replacement_keeps_wedged_predecessor_unavailable_until_swap() {
    use std::time::Duration;

    use crate::{
        health::liveness,
        identity::basic::{ConnectionMode, RuntimeType},
        runtime::{PublishedRouting, StallReason},
        test_support::no_health_check,
    };

    for (port, incoming_overloaded) in [(9741, false), (9742, true)] {
        let registry = WorkerRegistry::new();
        let url = format!("grpc://127.0.0.1:{port}");
        let old: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        old.set_status(WorkerStatus::Ready);
        let id = registry.register(Arc::clone(&old)).expect("registers");
        let old_rt = old.runtime_state().expect("old runtime");
        old_rt.note_load_record();
        old_rt.note_engine_stall(true);
        assert!(old.set_stall(Some(StallReason::Wedged)));
        assert!(!old.is_available());
        assert!(!old.published_available());

        let next: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .build(),
        );
        next.set_status(WorkerStatus::Ready);
        if incoming_overloaded {
            next.runtime_state()
                .expect("next runtime")
                .set_overloaded(true);
        }

        let replaced = thread::scope(|scope| {
            let (prepared_rx, prepare_resume_tx) = registry.arm_after_leave_prepare_pause();
            let (deindex_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
            let task = scope.spawn(|| registry.replace(&id, Arc::clone(&next)));
            prepared_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("paused at after_leave_prepare");
            assert!(
                registry.is_current_handle(&old) && !registry.is_current_handle(&next),
                "incoming_overloaded={incoming_overloaded}"
            );
            assert!(
                !old_rt.pushes_load_records(),
                "prepare must forget inherited pushed_loads before swap (incoming_overloaded={incoming_overloaded})"
            );
            assert!(
                !old.published_available(),
                "wedged predecessor must not publish AVAILABLE_CODE at after_leave_prepare (incoming_overloaded={incoming_overloaded})"
            );
            assert!(
                !old.is_available(),
                "wedged predecessor must remain unavailable at after_leave_prepare (incoming_overloaded={incoming_overloaded})"
            );
            assert!(
                !old.routing_state().eligible(),
                "wedged predecessor must remain unroutable at after_leave_prepare (incoming_overloaded={incoming_overloaded})"
            );
            assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
            liveness::sweep_with(
                &old,
                Duration::from_secs(600),
                Duration::from_secs(600),
                Duration::from_secs(600),
            );
            assert_eq!(
                old.stall_reason(),
                Some(StallReason::Wedged),
                "concurrent sweep at after_leave_prepare must not clear Wedged before swap"
            );
            assert!(!old.is_available());
            let _ = prepare_resume_tx.send(());

            deindex_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("paused at before_model_deindex");
            assert!(
                !old.published_available()
                    && !old.is_available()
                    && !old.routing_state().eligible(),
                "wedged predecessor still in routing indexes must stay unavailable at before_model_deindex (incoming_overloaded={incoming_overloaded})"
            );
            if incoming_overloaded {
                assert!(old.is_overloaded());
                assert_ne!(old_rt.published_routing(), PublishedRouting::Available);
            }
            let _ = deindex_resume_tx.send(());

            task.join().expect("replace thread finished")
        });

        assert!(replaced);
        assert!(registry.is_current_handle(&next) && !registry.is_current_handle(&old));
        assert_eq!(next.stall_reason(), None);
        let next_rt = next.runtime_state().expect("next runtime");
        assert!(Arc::ptr_eq(&old_rt, &next_rt));
        assert!(!next_rt.engine_stalled());
        assert!(!next_rt.pushes_load_records());
        if incoming_overloaded {
            assert!(next.is_overloaded());
            assert!(!next.is_available());
            assert!(!next.published_available());
            assert!(next.routing_state().eligible_ignoring_overload());
            assert_eq!(registry.overloaded_worker_count("m"), 1);
        } else {
            assert!(!next.is_overloaded());
            assert!(next.is_available());
            assert!(next.published_available());
            assert!(next.routing_state().eligible());
            assert_eq!(registry.overloaded_worker_count("m"), 0);
        }
    }

    let registry = WorkerRegistry::new();
    let url = "grpc://127.0.0.1:9743";
    let make_grpc = |rt_type| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(rt_type)
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let old = make_grpc(RuntimeType::Sglang);
    let id = registry.register(Arc::clone(&old)).expect("registers");
    let old_rt = old.runtime_state().expect("old runtime");
    old_rt.note_load_record();
    old_rt.note_engine_stall(true);
    assert!(old.set_stall(Some(StallReason::Wedged)));

    let next = make_grpc(RuntimeType::Vllm);
    let replaced = thread::scope(|scope| {
        let (deindex_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
        let task = scope.spawn(|| registry.replace(&id, Arc::clone(&next)));
        deindex_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at before_model_deindex");
        assert!(registry.is_current_handle(&next));
        liveness::note_load_record(&next, &old_rt);
        liveness::on_load_report(
            &next,
            Some(&old_rt),
            0,
            Some(Duration::from_secs(600)),
            true,
            None,
        );
        let _ = deindex_resume_tx.send(());
        task.join().expect("replace thread finished")
    });
    assert!(replaced);
    assert!(old_rt.pushes_load_records());
    assert!(old_rt.engine_stalled());
    assert_eq!(next.stall_reason(), Some(StallReason::Wedged));
}

#[test]
fn predecessor_cannot_repair_stale_state_with_closed_breaker_over_open_successor() {
    use std::time::Duration;

    use crate::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        identity::basic::{ConnectionMode, RuntimeType},
        test_support::no_health_check,
    };

    let registry = WorkerRegistry::new();
    let url = "grpc://127.0.0.1:9744";
    let make_grpc = |failure_threshold| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let old = make_grpc(10);
    let id = registry.register(Arc::clone(&old)).expect("registers");
    let old_rt = old.runtime_state().expect("old runtime");
    assert!(old.published_available());

    let next = make_grpc(1);
    let replaced = thread::scope(|scope| {
        let (inserted_rx, insert_resume_tx) = registry.arm_after_replace_worker_insert_pause();
        let task = scope.spawn(|| registry.replace(&id, Arc::clone(&next)));
        inserted_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_replace_worker_insert");

        let exposed = registry.get_by_url(url).expect("successor exposed");
        assert!(Arc::ptr_eq(&exposed, &next));

        // Successor trips its own breaker while a routing writer holds routing_seq,
        // marking published_state stale; predecessor then records a below-threshold failure.
        let writer = old_rt.begin_routing_write();
        exposed.record_circuit_breaker_outcome(false);
        assert_eq!(exposed.circuit_breaker_state(), CircuitState::Open);
        drop(writer);
        old.record_circuit_breaker_outcome(false);

        // Even if published_state is marked stale again while still paused after insert,
        // the predecessor must already be retired so it cannot repair stale with its closed breaker.
        old_rt.with_publish_lock(|| old_rt.mark_published_stale());
        old.record_circuit_breaker_outcome(false);

        let _ = insert_resume_tx.send(());
        task.join().expect("replace thread finished")
    });

    assert!(replaced);
    assert!(Arc::ptr_eq(
        &old_rt,
        &next.runtime_state().expect("next runtime")
    ));
    assert_eq!(next.circuit_breaker_state(), CircuitState::Open);
    assert!(
        !next.published_available(),
        "predecessor's closed breaker must not leave AVAILABLE_CODE published over open successor"
    );
    assert!(
        !next.routing_state().can_execute,
        "routing_state must not trust stale AVAILABLE_CODE when successor breaker is open"
    );
}

#[test]
fn still_indexed_predecessor_cannot_route_through_open_breaker_after_different_config_swap() {
    use std::time::Duration;

    use crate::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        identity::basic::{ConnectionMode, RuntimeType},
        test_support::no_health_check,
    };

    let registry = WorkerRegistry::new();
    let make_grpc = |url: &str, failure_threshold| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    // Case 1: predecessor breaker trips at `after_leave_prepare`; successor publishes its closed
    // breaker during `write_worker_entry` before `old` leaves `model_index`.
    let url = "grpc://127.0.0.1:9745";
    let old = make_grpc(url, 1);
    let id = registry.register(Arc::clone(&old)).expect("registers");
    let next = make_grpc(url, 10);

    let replaced = thread::scope(|scope| {
        let (prep_rx, prep_resume_tx) = registry.arm_after_leave_prepare_pause();
        let (deindex_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
        let task = scope.spawn(|| registry.replace(&id, Arc::clone(&next)));

        prep_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_leave_prepare");
        old.record_circuit_breaker_outcome(false);
        assert_eq!(old.circuit_breaker_state(), CircuitState::Open);
        assert!(!old.is_available());
        assert!(!old.routing_state().can_execute);

        let _ = prep_resume_tx.send(());
        deindex_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at before_model_deindex");

        let indexed = registry.get_workers_filtered(Some("m"), None, None, None, false);
        assert_eq!(indexed.len(), 1);
        assert!(
            Arc::ptr_eq(&indexed[0], &old),
            "predecessor is still in model_index before deindexing"
        );
        assert!(
            !indexed[0].is_available(),
            "still-indexed predecessor with open breaker must not appear available through successor's AVAILABLE_CODE"
        );
        assert!(
            !indexed[0].routing_state().can_execute,
            "still-indexed predecessor with open breaker must not report can_execute=true through successor's AVAILABLE_CODE"
        );
        assert!(!indexed[0].published_available());
        assert!(next.is_available());
        assert!(next.routing_state().can_execute);

        let _ = deindex_resume_tx.send(());
        task.join().expect("replace thread finished")
    });
    assert!(replaced);
    assert!(!old.is_available());
    assert!(!old.routing_state().can_execute);
    assert!(next.is_available());
    assert!(next.routing_state().can_execute);

    // Case 2: predecessor breaker is already open before replace begins; `prepare` must not
    // overwrite the shared runtime with the successor's closed breaker before supersession.
    let url2 = "grpc://127.0.0.1:9746";
    let old2 = make_grpc(url2, 1);
    let id2 = registry.register(Arc::clone(&old2)).expect("registers");
    old2.record_circuit_breaker_outcome(false);
    assert_eq!(old2.circuit_breaker_state(), CircuitState::Open);
    let next2 = make_grpc(url2, 10);

    let replaced2 = thread::scope(|scope| {
        let (prep_rx, prep_resume_tx) = registry.arm_after_leave_prepare_pause();
        let task = scope.spawn(|| registry.replace(&id2, Arc::clone(&next2)));

        prep_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_leave_prepare");
        assert!(
            !old2.is_available(),
            "predecessor with pre-existing open breaker must remain unavailable at after_leave_prepare"
        );
        assert!(
            !old2.routing_state().can_execute,
            "predecessor with pre-existing open breaker must keep can_execute=false at after_leave_prepare"
        );
        assert!(!old2.published_available());

        let _ = prep_resume_tx.send(());
        task.join().expect("replace thread finished")
    });
    assert!(replaced2);
    assert!(!old2.is_available());
    assert!(!old2.routing_state().can_execute);
    assert!(next2.is_available());
    assert!(next2.routing_state().can_execute);
}

#[test]
fn removed_worker_deferred_publish_cannot_overwrite_re_registered_worker_gauge() {
    use crate::{
        metrics::series::{self as worker_series, WorkerSeriesRecorder},
        test_support::no_health_check,
    };

    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let url = "http://remove-deferred-publish-gauge-overwrite:8080";
    let make_worker = || -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let state_gauge = |state: &str, reason: &str| -> Option<f64> {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        let prefix =
            format!("smg_worker_state{{worker=\"{url}\",state=\"{state}\",reason=\"{reason}\"}} ");
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .map(|value| value.parse().expect("numeric gauge"))
    };

    let registry = WorkerRegistry::new();
    let old = make_worker();
    let old_rt = old.runtime_state().expect("old runtime");

    metrics::with_local_recorder(&recorder, || {
        let old_id = registry
            .register(Arc::clone(&old))
            .expect("first worker registers");
        assert_eq!(state_gauge("available", "none"), Some(1.0));

        // Hold a routing writer across removal's demotion so `demote_before_removal` cannot get
        // a stable snapshot and arms a pending publish on the departing worker's runtime.
        let writer = old_rt.begin_routing_write();
        assert!(registry.remove(&old_id).is_some());

        let fresh = make_worker();
        let fresh_id = registry
            .register(Arc::clone(&fresh))
            .expect("fresh worker registers at same URL");
        assert_eq!(state_gauge("available", "none"), Some(1.0));

        // Dropping the departed worker's writer (and any stale-handle write) must not flush
        // `excluded/not_ready` onto the fresh registration's reactivated URL series.
        drop(writer);
        old.set_status(WorkerStatus::Failed);

        assert_eq!(
            state_gauge("available", "none"),
            Some(1.0),
            "departed worker's deferred publish must not clear fresh registration's available gauge"
        );
        assert_ne!(
            state_gauge("excluded", "not_ready"),
            Some(1.0),
            "departed worker's deferred publish must not set excluded/not_ready on fresh registration"
        );

        assert!(registry.remove(&fresh_id).is_some());
    });
}

#[test]
fn supersession_advances_published_word_and_invalidates_outgoing_handle_summaries() {
    use std::time::Duration;

    use crate::{
        health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
        identity::basic::{ConnectionMode, RuntimeType},
        runtime::{published_word, PoolRoutingSummary},
        test_support::no_health_check,
    };

    let make_grpc = |url: &str, failure_threshold| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    // Case 1: direct Ready-to-Ready handoff with identical breaker config keeps `AVAILABLE_CODE`
    // unchanged, yet superseding `old` flips `old.published_available()` to `false`, so it must
    // advance `published_word()` and invalidate `from_workers` summaries attached to `old`.
    let old = make_grpc("grpc://127.0.0.1:9751", 5);
    let next = make_grpc("grpc://127.0.0.1:9751", 5);
    let old_rt = old.runtime_state().expect("old runtime");
    let old_summary =
        PoolRoutingSummary::from_workers(&[Arc::clone(&old)]).expect("handle summary");
    let rt_summary = PoolRoutingSummary::from_runtimes(&[Arc::clone(&old_rt)]);
    assert!(old.published_available());
    assert!(old_summary.all_available());
    assert!(rt_summary.all_available());

    assert!(next.inherit_shared_state_from(&*old));
    let word_before = published_word();
    old.abort_background_tasks();
    let word_after_first = published_word();
    assert!(
        word_after_first > word_before,
        "first supersession must advance published_word() when published_available() flips false"
    );
    assert!(!old.published_available());
    assert!(next.published_available());
    assert!(
        old_summary.try_snapshot().is_none(),
        "summaries attached to the outgoing handle must be invalidated on supersession"
    );
    assert!(!old_summary.all_available());
    assert!(
        PoolRoutingSummary::from_workers(&[Arc::clone(&old)]).is_none(),
        "a superseded handle must not build a standing PoolRoutingSummary"
    );
    assert!(
        rt_summary.all_available(),
        "from_runtimes summary follows the shared runtime and stays live"
    );
    old.abort_background_tasks();
    assert!(!old.published_available());
    assert!(next.published_available());
    assert!(rt_summary.all_available());

    // Case 2: registry Ready-to-Ready swap paused before model deindex; the outgoing handle's
    // summary and cached `published_word()` must already be invalidated while `old` is indexed.
    let registry = WorkerRegistry::new();
    let reg_old = make_grpc("grpc://127.0.0.1:9752", 1);
    let reg_id = registry.register(Arc::clone(&reg_old)).expect("registers");
    let reg_next = make_grpc("grpc://127.0.0.1:9752", 10);
    let reg_old_summary =
        PoolRoutingSummary::from_workers(&[Arc::clone(&reg_old)]).expect("outgoing summary");
    assert!(reg_old_summary.all_available());

    let replaced = thread::scope(|scope| {
        let (prep_rx, prep_resume_tx) = registry.arm_after_leave_prepare_pause();
        let (deindex_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
        let task = scope.spawn(|| registry.replace(&reg_id, Arc::clone(&reg_next)));

        prep_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at after_leave_prepare");
        reg_old.record_circuit_breaker_outcome(false);
        assert_eq!(reg_old.circuit_breaker_state(), CircuitState::Open);
        assert!(!reg_old_summary.all_available());

        let word_before_swap = published_word();
        let _ = prep_resume_tx.send(());
        deindex_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("paused at before_model_deindex");

        assert!(
            published_word() > word_before_swap,
            "swap supersession must advance published_word() before model deindex"
        );
        assert!(
            reg_old_summary.try_snapshot().is_none(),
            "outgoing handle's PoolRoutingSummary must not flip back to Available via successor's closed breaker"
        );
        assert!(!reg_old_summary.all_available());
        assert!(!reg_old.published_available());
        assert!(reg_next.published_available());

        let _ = deindex_resume_tx.send(());
        task.join().expect("replace thread finished")
    });
    assert!(replaced);
    let reg_next_summary =
        PoolRoutingSummary::from_workers(&[Arc::clone(&reg_next)]).expect("successor summary");
    assert!(reg_next_summary.all_available());
}

#[test]
fn contended_different_breaker_replace_preserves_generation_pool_summary() {
    use crate::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::{ConnectionMode, RuntimeType},
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry as GenericWorkerRegistry},
        runtime::{PoolRoutingSummary, PublishedRouting, AVAILABLE_CODE, STALE_BIT},
        test_support::no_health_check,
    };

    let make_grpc = |url: &str, model: &str, failure_threshold| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    ..CircuitBreakerConfig::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = GenericWorkerRegistry::<RoutingSnapshot>::new();
    let old = make_grpc("grpc://127.0.0.1:9755", "m", 1);
    let old_rt = old.runtime_state().expect("old runtime");
    let id = registry.register(Arc::clone(&old)).expect("registers");
    assert_eq!(old_rt.published_state(), AVAILABLE_CODE);
    let old_gen_summary = registry
        .generation("m")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("initial generation summary")
        .clone();
    assert!(old_gen_summary.all_available());

    let next = make_grpc("grpc://127.0.0.1:9755", "m", 10);
    let writer = old_rt.begin_routing_write();
    assert!(registry.replace(&id, Arc::clone(&next)));

    assert_ne!(
        old_rt.published_state() & STALE_BIT,
        0,
        "contended replace must mark published_state stale until writer exits"
    );
    assert!(
        old_gen_summary.try_snapshot().is_none(),
        "predecessor generation summary must be invalidated on swap"
    );

    let direct_summary = PoolRoutingSummary::from_workers(&[Arc::clone(&next)])
        .expect("from_workers must attach to successor before corrective publish runs");
    assert_eq!(
        direct_summary
            .try_snapshot()
            .expect("quiescent stale snapshot")
            .count(PublishedRouting::Other),
        1,
        "stale summary must remain conservative until corrective publish lands"
    );
    let gen_summary = registry
        .generation("m")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect(
            "new generation must keep O(1) pool summary across contended different-breaker replace",
        )
        .clone();
    assert!(!gen_summary.all_available());

    drop(writer);
    assert_eq!(old_rt.published_state(), AVAILABLE_CODE);
    assert!(
        gen_summary.all_available(),
        "new generation summary must flip available after writer-drop repair"
    );
    assert!(direct_summary.all_available());

    // Already-stale predecessor word must still transfer breaker ownership on contended replace.
    let old2 = make_grpc("grpc://127.0.0.1:9756", "m2", 1);
    let old2_rt = old2.runtime_state().expect("old2 runtime");
    let id2 = registry.register(Arc::clone(&old2)).expect("registers 2");
    old2_rt.with_publish_lock(|| old2_rt.mark_published_stale());
    let next2 = make_grpc("grpc://127.0.0.1:9756", "m2", 10);
    let writer2 = old2_rt.begin_routing_write();
    assert!(registry.replace(&id2, Arc::clone(&next2)));

    let gen2_summary = registry
        .generation("m2")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect(
            "already-stale contended replace must still transfer ownership for generation summary",
        )
        .clone();
    assert!(!gen2_summary.all_available());

    drop(writer2);
    assert_eq!(old2_rt.published_state(), AVAILABLE_CODE);
    assert!(gen2_summary.all_available());
}

#[derive(Debug)]
struct ForwardingAsAnyWrapper {
    inner: BasicWorker,
    allow_inherit: bool,
    inherit_called: Arc<AtomicBool>,
}

#[async_trait::async_trait]
impl Worker for ForwardingAsAnyWrapper {
    fn as_any(&self) -> &dyn Any {
        self.inner.as_any()
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }
    fn revision(&self) -> u64 {
        self.inner.revision()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }
    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        self.inner.runtime_state()
    }
    fn inherit_shared_state_from(&self, other: &dyn Worker) -> bool {
        self.inherit_called.store(true, Ordering::SeqCst);
        self.allow_inherit && self.inner.inherit_shared_state_from(other)
    }
    fn load(&self) -> usize {
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }
    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }
    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
    fn models(&self) -> Vec<ModelCard> {
        self.inner.models()
    }
    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.inner.any_model(pred)
    }
}

#[test]
fn replace_preserves_custom_wrapper_inherit_shared_state_policy() {
    use crate::test_support::no_health_check;

    let registry = WorkerRegistry::new();
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9757")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    old.set_status(WorkerStatus::Ready);
    let old_rt = old.runtime_state().expect("old runtime");
    let id = registry.register(Arc::clone(&old)).expect("registers");

    // Case 1: wrapper forwarding as_any() whose inherit_shared_state_from() returns false
    // must keep its own Pending runtime instead of silently inheriting Ready from old.
    let declined_called = Arc::new(AtomicBool::new(false));
    let declined_inner = BasicWorkerBuilder::new("http://127.0.0.1:9757")
        .model(ModelCard::new("m"))
        .build();
    assert_eq!(declined_inner.status(), WorkerStatus::Pending);
    let declined_rt = declined_inner.runtime_state().expect("declined runtime");
    let declined: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: declined_inner,
        allow_inherit: false,
        inherit_called: Arc::clone(&declined_called),
    });

    assert!(registry.replace(&id, Arc::clone(&declined)));
    assert!(
        declined_called.load(Ordering::SeqCst),
        "replace() must dispatch inherit_shared_state_from() on wrapper workers"
    );
    assert_eq!(
        declined.status(),
        WorkerStatus::Pending,
        "Pending wrapper declining state inheritance must not inherit predecessor's Ready runtime"
    );
    assert!(
        Arc::ptr_eq(&declined.runtime_state().expect("rt"), &declined_rt),
        "declining wrapper must retain its own runtime"
    );
    assert!(
        !Arc::ptr_eq(&declined.runtime_state().expect("rt"), &old_rt),
        "declining wrapper must not adopt predecessor runtime"
    );
    assert!(!old.published_available());

    // Case 2: wrapper whose inherit_shared_state_from() delegates still inherits Ready.
    let old2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9758")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    old2.set_status(WorkerStatus::Ready);
    let old2_rt = old2.runtime_state().expect("old2 runtime");
    let id2 = registry.register(Arc::clone(&old2)).expect("registers 2");
    let accepted_called = Arc::new(AtomicBool::new(false));
    let accepted: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: BasicWorkerBuilder::new("http://127.0.0.1:9758")
            .model(ModelCard::new("m"))
            .build(),
        allow_inherit: true,
        inherit_called: Arc::clone(&accepted_called),
    });
    assert!(registry.replace(&id2, Arc::clone(&accepted)));
    assert!(accepted_called.load(Ordering::SeqCst));
    assert_eq!(accepted.status(), WorkerStatus::Ready);
    assert!(Arc::ptr_eq(
        &accepted.runtime_state().expect("rt"),
        &old2_rt
    ));
}

#[test]
fn replacing_wrapper_around_same_inner_worker_preserves_publish_ownership() {
    use std::sync::atomic::AtomicUsize;

    use crate::{
        identity::basic::RuntimeType,
        runtime::{WorkerReadinessObserver, AVAILABLE_CODE, STALE_BIT},
        test_support::{count_worker_reads, no_health_check},
    };

    #[derive(Debug)]
    struct Spy {
        worker: Arc<dyn Worker>,
        observed: parking_lot::Mutex<Vec<bool>>,
    }
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.observed
                .lock()
                .push(self.worker.routing_state().eligible_ignoring_overload());
        }
    }

    let registry = WorkerRegistry::new();
    let inner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9761")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build(),
    );
    inner.set_status(WorkerStatus::Ready);
    let rt = inner.runtime_state().expect("inner runtime");
    let spy = Arc::new(Spy {
        worker: Arc::clone(&inner),
        observed: parking_lot::Mutex::new(Vec::new()),
    });
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let w1 = count_worker_reads(Arc::clone(&inner), Arc::new(AtomicUsize::new(0)));
    let w2 = count_worker_reads(Arc::clone(&inner), Arc::new(AtomicUsize::new(0)));
    let id = registry.register(w1).expect("registers");
    assert!(registry.replace(&id, Arc::clone(&w2)));

    spy.observed.lock().clear();
    w2.set_status(WorkerStatus::NotReady);
    assert_eq!(
        rt.published_state() & STALE_BIT,
        0,
        "replacing wrapper around same inner worker must not leave publication stale"
    );
    assert_eq!(*spy.observed.lock(), vec![false]);

    w2.set_status(WorkerStatus::Ready);
    assert_eq!(
        rt.published_state(),
        AVAILABLE_CODE,
        "inner worker must still publish AVAILABLE_CODE after wrapper-to-wrapper replace"
    );
    assert!(w2.published_available());
    assert_eq!(
        *spy.observed.lock(),
        vec![false, true],
        "NotReady -> Ready recovery must notify readiness observers"
    );

    // Also verify HTTP (retire_engine) wrapper-to-wrapper replace preserves an armed pending retry.
    let http_inner = ready_worker("http://127.0.0.1:9765", "m");
    let http_rt = http_inner.runtime_state().expect("http runtime");
    let hw1 = count_worker_reads(Arc::clone(&http_inner), Arc::new(AtomicUsize::new(0)));
    let hw2 = count_worker_reads(Arc::clone(&http_inner), Arc::new(AtomicUsize::new(0)));
    let hid = registry.register(hw1).expect("registers http");
    let writer = http_rt.begin_routing_write();
    http_inner.set_status(WorkerStatus::NotReady);
    assert_ne!(http_rt.published_state() & STALE_BIT, 0);
    assert!(registry.replace(&hid, Arc::clone(&hw2)));
    drop(writer);
    assert_eq!(
        http_rt.published_state() & STALE_BIT,
        0,
        "retire_engine wrapper replace must not clear inner worker's pending publish"
    );
}

#[test]
fn registering_retained_clone_after_removal_reclaims_publish_ownership() {
    use crate::{
        identity::basic::RuntimeType,
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry as TypedWorkerRegistry},
        runtime::{PoolRoutingSummary, AVAILABLE_CODE, STALE_BIT},
        test_support::no_health_check,
    };

    let registry = TypedWorkerRegistry::<RoutingSnapshot>::new();
    let old_bw = BasicWorkerBuilder::new("grpc://127.0.0.1:9762")
        .model(ModelCard::new("m"))
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .health_config(no_health_check())
        .build();
    old_bw.set_status(WorkerStatus::Ready);
    let retained_clone = old_bw.clone();
    let unregistered_clone = old_bw.clone();

    let id = registry.register(Arc::new(old_bw)).expect("registers");
    assert!(registry.remove(&id).is_some());

    // Removal demoted the shared runtime and revoked the clone's generation; transitioning the
    // unregistered clone back to Ready leaves publication stale until registration reclaims it.
    retained_clone.set_status(WorkerStatus::Ready);
    let clone_arc: Arc<dyn Worker> = Arc::new(retained_clone);
    let rt = clone_arc.runtime_state().expect("shared runtime");
    assert_ne!(rt.published_state() & STALE_BIT, 0);

    let _id2 = registry
        .register(Arc::clone(&clone_arc))
        .expect("re-registers retained clone");

    assert_eq!(
        rt.published_state(),
        AVAILABLE_CODE,
        "re-registered concrete clone must publish AVAILABLE_CODE without STALE_BIT"
    );
    let gen_summary = registry
        .generation("m")
        .pool_summary(RoutingPool::GrpcPipelineRegular)
        .expect("re-registered concrete clone must attach a generation PoolRoutingSummary")
        .clone();
    assert!(gen_summary.all_available());
    assert!(PoolRoutingSummary::from_workers(&[Arc::clone(&clone_arc)]).is_some());

    clone_arc.set_status(WorkerStatus::NotReady);
    assert_eq!(rt.published_state() & STALE_BIT, 0);
    assert!(!gen_summary.all_available());

    clone_arc.set_status(WorkerStatus::Ready);
    assert_eq!(rt.published_state(), AVAILABLE_CODE);
    assert!(gen_summary.all_available());

    assert!(
        PoolRoutingSummary::from_workers(&[Arc::new(unregistered_clone) as Arc<dyn Worker>])
            .is_none(),
        "another unregistered clone must remain revoked"
    );
}

#[test]
fn overloaded_replacement_publishes_overload_when_predecessor_hides_runtime() {
    use crate::{
        registry::{RoutingPool, RoutingSnapshot, WorkerRegistry as TypedWorkerRegistry},
        runtime::AVAILABLE_CODE,
        test_support::without_runtime_state,
    };

    let registry = TypedWorkerRegistry::<RoutingSnapshot>::new();
    let old = without_runtime_state(ready_worker("http://127.0.0.1:9763", "old"));
    let id = registry.register(Arc::clone(&old)).expect("registers");

    let next = ready_worker("http://127.0.0.1:9763", "new");
    let next_rt = next.runtime_state().expect("next runtime");
    assert_eq!(next_rt.published_state(), AVAILABLE_CODE);
    next_rt.set_overloaded(true);

    assert!(registry.replace(&id, Arc::clone(&next)));
    assert!(next.is_overloaded());
    assert_ne!(
        next_rt.published_state(),
        AVAILABLE_CODE,
        "pre-seeded overload on concrete successor must be published before insertion"
    );
    assert!(
        !next.is_available(),
        "overloaded replacement must not advertise availability via stale AVAILABLE_CODE"
    );
    assert!(!next.published_available());
    let state = next.routing_state();
    assert!(state.overloaded && !state.eligible());
    assert_eq!(registry.overloaded_worker_count("new"), 1);
    let summary = registry
        .generation("new")
        .pool_summary(RoutingPool::HttpRegular)
        .expect("successor pool summary")
        .clone();
    assert!(!summary.all_available());
}

#[test]
fn predecessor_probe_cannot_admit_unprobed_wrapper_declining_inheritance() {
    use crate::{
        health::port::{HealthSink, ProbeAnswer},
        test_support::no_health_check,
    };

    let registry = WorkerRegistry::new();
    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9764")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    old.set_status(WorkerStatus::Ready);
    let old_revision = old.revision();
    assert_eq!(old_revision, 0);
    let id = registry.register(Arc::clone(&old)).expect("registers");

    let declined: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: BasicWorkerBuilder::new("http://127.0.0.1:9764")
            .model(ModelCard::new("m"))
            .build(),
        allow_inherit: false,
        inherit_called: Arc::new(AtomicBool::new(false)),
    });
    assert_eq!(declined.status(), WorkerStatus::Pending);
    assert_eq!(declined.revision(), 0);

    assert!(registry.replace(&id, Arc::clone(&declined)));
    assert!(
        declined.revision() > old_revision,
        "replacement declining inheritance must advance revision past predecessor"
    );

    let answer = registry.probe_outcome(&id, true, old_revision, WorkerStatus::Ready);
    assert!(
        matches!(answer, ProbeAnswer::Stale),
        "predecessor probe at revision {old_revision} must be rejected as Stale, got {answer:?}"
    );
    assert_eq!(
        declined.status(),
        WorkerStatus::Pending,
        "unprobed replacement declining inheritance must stay Pending after predecessor probe"
    );

    // Also verify when predecessor already had a higher revision than a fresh wrapper's 0.
    declined.runtime_state().expect("rt").raise_revision_to(5);
    let prev_rev = declined.revision();
    let declined2: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: BasicWorkerBuilder::new("http://127.0.0.1:9764")
            .model(ModelCard::new("m"))
            .build(),
        allow_inherit: false,
        inherit_called: Arc::new(AtomicBool::new(false)),
    });
    assert!(registry.replace(&id, Arc::clone(&declined2)));
    assert!(declined2.revision() > prev_rev);
    assert!(matches!(
        registry.probe_outcome(&id, true, prev_rev, WorkerStatus::Pending),
        ProbeAnswer::Stale
    ));
    assert_eq!(declined2.status(), WorkerStatus::Pending);
}

#[test]
fn replaying_handoff_in_wrapper_replace_preserves_receiver_publish_ownership() {
    use crate::{
        health::circuit_breaker::CircuitBreakerConfig,
        runtime::{WorkerReadinessObserver, AVAILABLE_CODE, STALE_BIT},
        test_support::no_health_check,
    };

    #[derive(Debug)]
    struct Spy {
        worker: Arc<dyn Worker>,
        observed: parking_lot::Mutex<Vec<bool>>,
    }
    impl WorkerReadinessObserver for Spy {
        fn on_readiness_changed(&self) {
            self.observed
                .lock()
                .push(self.worker.routing_state().eligible_ignoring_overload());
        }
    }

    let registry = WorkerRegistry::new();

    // Case 1: same circuit-breaker config; direct handoff followed by delegating wrapper replace.
    let a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9766")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    a.set_status(WorkerStatus::Ready);
    let rt = a.runtime_state().expect("runtime");
    let id = registry.register(Arc::clone(&a)).expect("registers");

    let b_inner = BasicWorkerBuilder::new("http://127.0.0.1:9766")
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .build();
    assert!(b_inner.inherit_shared_state_from(&*a));
    let w: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: b_inner,
        allow_inherit: true,
        inherit_called: Arc::new(AtomicBool::new(false)),
    });
    let spy = Arc::new(Spy {
        worker: Arc::clone(&w),
        observed: parking_lot::Mutex::new(Vec::new()),
    });
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    assert!(registry.replace(&id, Arc::clone(&w)));
    spy.observed.lock().clear();

    w.set_status(WorkerStatus::NotReady);
    assert_eq!(
        rt.published_state() & STALE_BIT,
        0,
        "replaying handoff in wrapper replace must not revoke receiver publish ownership"
    );
    assert_eq!(*spy.observed.lock(), vec![false]);

    w.set_status(WorkerStatus::Ready);
    assert_eq!(rt.published_state(), AVAILABLE_CODE);
    assert_eq!(
        *spy.observed.lock(),
        vec![false, true],
        "NotReady -> Ready recovery must notify readiness observers after replayed handoff"
    );

    // Case 2: different circuit-breaker config; also confirm an unrelated worker whose private
    // runtime happens to have the same generation number cannot claim ownership from inactive A.
    let a2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9767")
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    a2.set_status(WorkerStatus::Ready);
    let rt2 = a2.runtime_state().expect("runtime2");
    let id2 = registry.register(Arc::clone(&a2)).expect("registers a2");

    let diff_cb = CircuitBreakerConfig {
        failure_threshold: 1,
        ..Default::default()
    };
    let b2_inner = BasicWorkerBuilder::new("http://127.0.0.1:9767")
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .circuit_breaker_config(diff_cb.clone())
        .build();
    let b2_breaker_id = b2_inner.breaker_id();
    assert!(b2_inner.inherit_shared_state_from(&*a2));
    let w2: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWrapper {
        inner: b2_inner,
        allow_inherit: true,
        inherit_called: Arc::new(AtomicBool::new(false)),
    });
    let spy2 = Arc::new(Spy {
        worker: Arc::clone(&w2),
        observed: parking_lot::Mutex::new(Vec::new()),
    });
    let _guard2 =
        rt2.register_readiness_observer(Arc::clone(&spy2) as Arc<dyn WorkerReadinessObserver>);

    assert!(registry.replace(&id2, Arc::clone(&w2)));

    let unrelated = BasicWorkerBuilder::new("http://127.0.0.1:9767")
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .circuit_breaker_config(diff_cb)
        .build();
    let unrelated_rt = unrelated.runtime_state().expect("unrelated runtime");
    while unrelated.publish_generation() < rt2.publish_generation() {
        unrelated.claim_publish_generation(&unrelated_rt);
    }
    assert!(unrelated.inherit_shared_state_from(&*a2));
    assert!(
        !unrelated.is_active_publisher(&rt2),
        "unrelated worker adopting from inactive A must not keep its private generation on rt2"
    );
    assert_eq!(rt2.published_breaker(), b2_breaker_id);

    spy2.observed.lock().clear();
    w2.set_status(WorkerStatus::NotReady);
    assert_eq!(rt2.published_state() & STALE_BIT, 0);
    w2.set_status(WorkerStatus::Ready);
    assert_eq!(rt2.published_state(), AVAILABLE_CODE);
    assert_eq!(*spy2.observed.lock(), vec![false, true]);
}

#[test]
fn replacement_across_runtimeless_worker_preserves_monotonic_revision() {
    use crate::{
        health::port::{HealthSink, ProbeAnswer},
        test_support::without_runtime_state,
    };

    let registry = WorkerRegistry::new();
    let url = "http://127.0.0.1:9768";
    let a0 = ready_worker(url, "m");
    let id = registry.register(Arc::clone(&a0)).expect("registers a0");
    assert_eq!(a0.revision(), 0);

    let a1 = ready_worker(url, "m");
    assert!(registry.replace(&id, Arc::clone(&a1)));
    let a1_rev = a1.revision();
    assert_eq!(a1_rev, 1);

    let runtimeless = without_runtime_state(ready_worker(url, "m"));
    assert_eq!(runtimeless.revision(), 0);
    assert!(registry.replace(&id, Arc::clone(&runtimeless)));

    let stale = ready_worker(url, "stale");
    assert!(
        !registry.replace_claiming_local(&id, Arc::clone(&stale), 0),
        "stale revision 0 update must be rejected while runtimeless worker is installed"
    );
    assert!(
        !registry.replace_claiming_local(&id, Arc::clone(&stale), a1_rev),
        "stale revision 1 update targeting A must be rejected while runtimeless worker is installed"
    );
    assert!(matches!(
        registry.probe_outcome(&id, true, a1_rev, WorkerStatus::Ready),
        ProbeAnswer::Stale
    ));

    let (held, runtimeless_rev) = registry
        .get_with_revision(&id)
        .expect("runtimeless effective revision");
    assert!(Arc::ptr_eq(&held, &runtimeless));
    assert_eq!(runtimeless_rev, 2);

    let c = ready_worker(url, "c");
    assert!(
        registry.replace_claiming_local(&id, Arc::clone(&c), runtimeless_rev),
        "fresh guarded replacement using effective revision {runtimeless_rev} must succeed while runtimeless worker is installed"
    );
    assert!(
        c.revision() > a1_rev,
        "replacement after runtimeless worker must advance revision past A ({a1_rev}), got {}",
        c.revision()
    );
    assert_eq!(c.revision(), 3);

    assert!(
        !registry.replace_claiming_local(&id, Arc::clone(&stale), a1_rev),
        "delayed replace_claiming_local targeting A (revision {a1_rev}) must not overwrite C"
    );
    assert!(Arc::ptr_eq(&registry.get(&id).expect("present"), &c));

    let c_rev = c.revision();
    let d = ready_worker(url, "d");
    assert!(registry.replace_claiming_local(&id, Arc::clone(&d), c_rev));
    assert_eq!(d.revision(), c_rev + 1);
}

#[test]
fn wrapper_exposing_runtime_uses_same_revision_for_zmq_connect_signal() {
    use std::sync::atomic::AtomicUsize;

    use crate::{
        health::port::HealthSink, registry::event::WorkerSignal, test_support::count_worker_reads,
    };

    let registry = WorkerRegistry::new();
    let url = "ipc:///tmp/zmq-wrapper-rev.ipc";
    let (tx, mut rx) = mpsc::unbounded_channel();

    let old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .build(),
    );
    assert_eq!(old.revision(), 0);
    let id = registry.register(Arc::clone(&old)).expect("registers old");

    let inner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .connect_signal_tx(tx)
            .build(),
    );
    let wrapped = count_worker_reads(Arc::clone(&inner), Arc::new(AtomicUsize::new(0)));
    assert_eq!(wrapped.status(), WorkerStatus::Pending);

    assert!(registry.replace(&id, Arc::clone(&wrapped)));
    assert_eq!(inner.revision(), 1);
    assert_eq!(
        wrapped.revision(),
        inner.revision(),
        "wrapper exposing inner runtime must report the same revision as the inner worker"
    );

    inner.signal_connected();
    let connected = match rx.try_recv().expect("connect signal sent") {
        WorkerSignal::Connected(connected) => connected,
        other @ WorkerSignal::LivenessMoved { .. } => {
            panic!("expected WorkerSignal::Connected, got {other:?}")
        }
    };
    assert_eq!(connected.revision, inner.revision());

    let promoted = registry.connected(&id, connected.revision);
    assert_eq!(
        promoted,
        Some((WorkerStatus::Pending, WorkerStatus::Ready)),
        "replacement wrapper must accept its own ZMQ handshake signal at revision {}",
        connected.revision
    );
    assert_eq!(wrapped.status(), WorkerStatus::Ready);
    assert!(registry
        .transition_status_if_revision(&id, 0, WorkerStatus::NotReady)
        .is_none());
    assert_eq!(
        registry.transition_status_if_revision(&id, connected.revision, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );
}

#[test]
fn detached_lock_cannot_mutate_or_read_stale_floor_of_reimported_mesh_worker() {
    use std::{sync::Arc, thread};

    use crate::registry::RemoteWorkerState;

    let registry = WorkerRegistry::new();
    let url = "http://127.0.0.1:9771";
    let worker_id_str = "mesh-reimport-detached-lock-1";
    let import = |version: u64, health: bool| RemoteWorkerState {
        worker_id: worker_id_str.to_string(),
        model_id: "m".to_string(),
        url: url.to_string(),
        health,
        version,
        spec: Vec::new(),
    };

    registry.on_remote_worker_state(&import(1, false));
    let id = WorkerId::from_string(worker_id_str.to_string());
    assert!(registry.replace(&id, ready_worker(url, "m")));
    assert_eq!(registry.get(&id).expect("w1").revision(), 1);

    let outcome = registry.with_another_write_before_the_lock(
        |reg| reg.apply_if_revision(&id, 1, |_| ((), Some(WorkerStatus::Ready))),
        |reg| {
            assert!(reg.remove(&id).is_some());
            reg.on_remote_worker_state(&import(2, false));
        },
    );
    assert!(
        outcome.is_none(),
        "delayed revision-1 transition on detached lock must be rejected for reimported worker"
    );
    let reimported = registry.get(&id).expect("reimported mesh worker");
    assert_eq!(reimported.revision(), 0);
    assert_eq!(
        reimported.status(),
        WorkerStatus::NotReady,
        "stale transition on detached lock must not promote reimported NotReady mesh worker"
    );

    let url0 = "http://127.0.0.1:9770";
    let worker_id_str0 = "mesh-reimport-detached-lock-0-to-0";
    let import0 = |version: u64, health: bool| RemoteWorkerState {
        worker_id: worker_id_str0.to_string(),
        model_id: "m".to_string(),
        url: url0.to_string(),
        health,
        version,
        spec: Vec::new(),
    };
    registry.on_remote_worker_state(&import0(1, false));
    let id0 = WorkerId::from_string(worker_id_str0.to_string());
    assert_eq!(registry.get(&id0).expect("w0").revision(), 0);
    let outcome0 = registry.with_another_write_before_the_lock(
        |reg| reg.apply_if_revision(&id0, 0, |_| ((), Some(WorkerStatus::Ready))),
        |reg| {
            assert!(reg.remove(&id0).is_some());
            reg.on_remote_worker_state(&import0(2, false));
        },
    );
    assert!(
        outcome0.is_none(),
        "delayed revision-0 transition on detached lock must be rejected for 0-to-0 reimported worker"
    );
    let reimported0 = registry.get(&id0).expect("reimported 0-to-0 mesh worker");
    assert_eq!(reimported0.revision(), 0);
    assert_eq!(
        reimported0.status(),
        WorkerStatus::NotReady,
        "stale revision-0 transition must not promote reimported NotReady mesh worker"
    );

    let url2 = "http://127.0.0.1:9772";
    let worker_id_str2 = "mesh-reimport-detached-lock-2";
    let import2 = |version: u64, health: bool| RemoteWorkerState {
        worker_id: worker_id_str2.to_string(),
        model_id: "m".to_string(),
        url: url2.to_string(),
        health,
        version,
        spec: Vec::new(),
    };
    registry.on_remote_worker_state(&import2(1, false));
    let id2 = WorkerId::from_string(worker_id_str2.to_string());
    assert!(registry.replace(&id2, ready_worker(url2, "m")));
    let stale_lock = registry
        .worker_mutation_locks
        .get(&id2)
        .expect("stale lock")
        .clone();
    assert_eq!(*stale_lock.lock(), 1);

    let hold = stale_lock.lock();
    let (replaced, snap, got, w2) = thread::scope(|scope| {
        let replace_handle =
            scope.spawn(|| registry.replace_claiming_local(&id2, ready_worker(url2, "stale"), 1));
        let probe_handle = scope.spawn(|| registry.snapshot_for_probe(&id2));
        let get_handle = scope.spawn(|| registry.get_with_revision(&id2));
        while Arc::strong_count(&stale_lock) < 5 {
            thread::yield_now();
        }
        registry.workers.remove(&id2);
        registry.url_to_id.remove(url2);
        registry.worker_origins.remove(&id2);
        registry.import_records.remove(&id2);
        registry.worker_mutation_locks.remove(&id2);

        registry.on_remote_worker_state(&import2(2, false));
        let w2 = registry.get(&id2).expect("reimported w2");
        assert_eq!(w2.revision(), 0);
        drop(hold);

        (
            replace_handle.join().expect("replace thread"),
            probe_handle.join().expect("probe thread"),
            get_handle.join().expect("get_with_revision thread"),
            w2,
        )
    });
    assert!(
        !replaced,
        "delayed revision-1 replace on detached lock must not overwrite reimported worker"
    );
    assert!(Arc::ptr_eq(&registry.get(&id2).expect("w2 present"), &w2));
    let snap = snap.expect("probe snapshot");
    assert!(Arc::ptr_eq(&snap.worker, &w2));
    assert_eq!(
        snap.revision, 0,
        "probe snapshot must not read stale floor 1 from detached lock"
    );
    let (got_worker, got_rev) = got.expect("get_with_revision");
    assert!(Arc::ptr_eq(&got_worker, &w2));
    assert_eq!(
        got_rev, 0,
        "get_with_revision must not read stale floor 1 from detached lock"
    );
}

#[cfg(feature = "workflow")]
#[test]
fn reregistering_reserved_zmq_parent_raises_revision_and_rejects_predecessor_signals() {
    use std::collections::HashMap;

    use crate::{
        health::port::{HealthSink, ProbeAnswer},
        identity::basic::ZmqRankDiscovery,
        registry::event::WorkerSignal,
        test_support::ScriptedAnswers,
    };

    for do_replace in [true, false] {
        let registry = WorkerRegistry::new();
        let base_url = if do_replace {
            "ipc:///tmp/zmq-reserved-rev1.ipc"
        } else {
            "ipc:///tmp/zmq-reserved-rev0.ipc"
        };
        let report = HashMap::from([
            ("max_num_seqs".to_owned(), "8".to_owned()),
            ("attn_dp_size".to_owned(), "2".to_owned()),
        ]);
        let build_parent = || -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Zmq)
                    .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                    .labels(report.clone())
                    .discovered_labels(report.clone())
                    .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                    .build(),
            )
        };

        let p0 = build_parent();
        let id = registry.register(Arc::clone(&p0)).expect("registers p0");
        let parent = if do_replace {
            let p1 = build_parent();
            assert!(registry.replace_claiming_local(&id, Arc::clone(&p1), 0));
            p1
        } else {
            p0
        };
        let parent_rev = parent.revision();
        assert_eq!(parent_rev, u64::from(do_replace));

        let ranks = registry
            .expand_connected_zmq_ranks(&id, parent_rev, &parent)
            .expect("expands ranks");
        assert_eq!(ranks.len(), 2);
        for (_, rank) in &ranks {
            assert_eq!(rank.revision(), 0, "fresh rank workers stay at revision 0");
        }
        assert!(registry.get(&id).is_none());
        assert_eq!(
            registry.get_id_by_url_or_reservation(base_url).as_ref(),
            Some(&id)
        );

        assert!(matches!(
            registry.probe_outcome(&id, true, parent_rev, WorkerStatus::Pending),
            ProbeAnswer::Stale
        ));
        assert!(registry
            .transition_status_if_revision(&id, parent_rev, WorkerStatus::Ready)
            .is_none());

        let (tx, mut rx) = mpsc::unbounded_channel();
        let fresh: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(base_url)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .connect_signal_tx(tx)
                .build(),
        );
        let re_id = registry
            .register(Arc::clone(&fresh))
            .expect("adopts reserved parent ID");
        assert_eq!(re_id, id);
        assert!(
            fresh.revision() > parent_rev,
            "re-registered reserved parent (do_replace={do_replace}) must advance past {parent_rev}, got {}",
            fresh.revision()
        );

        assert!(
            registry.connected(&id, parent_rev).is_none(),
            "stale predecessor ZMQ handshake at revision {parent_rev} must be rejected"
        );
        assert_eq!(fresh.status(), WorkerStatus::Pending);
        assert!(
            registry
                .transition_status_if_revision(&id, parent_rev, WorkerStatus::Ready)
                .is_none(),
            "stale predecessor transition at revision {parent_rev} must be rejected"
        );

        fresh.signal_connected();
        let connected = match rx.try_recv().expect("connect signal") {
            WorkerSignal::Connected(connected) => connected,
            other @ WorkerSignal::LivenessMoved { .. } => {
                panic!("expected Connected signal, got {other:?}")
            }
        };
        assert_eq!(connected.revision, fresh.revision());
        assert_eq!(
            registry.connected(&id, connected.revision),
            Some((WorkerStatus::Pending, WorkerStatus::Ready)),
            "fresh re-registered parent must accept its own ZMQ handshake at revision {}",
            connected.revision
        );
        assert_eq!(fresh.status(), WorkerStatus::Ready);
        assert_eq!(
            registry.transition_status_if_revision(&id, fresh.revision(), WorkerStatus::NotReady),
            Some((WorkerStatus::Ready, WorkerStatus::NotReady))
        );

        assert!(registry.remove(&id).is_some());
        for (rank_id, _) in ranks {
            assert!(registry.remove(&rank_id).is_some());
        }
        assert!(registry.worker_mutation_locks.is_empty());
    }
}

#[cfg(feature = "workflow")]
#[test]
fn failed_remove_if_cleanup_preserves_reserved_zmq_parent_floor() {
    use std::{collections::HashMap, thread, time::Duration};

    use crate::{
        health::port::HealthSink, identity::basic::ZmqRankDiscovery, test_support::ScriptedAnswers,
    };

    let registry = WorkerRegistry::new();
    let base_url = "ipc:///tmp/zmq-reap-race.ipc";
    let report = HashMap::from([
        ("max_num_seqs".to_owned(), "8".to_owned()),
        ("attn_dp_size".to_owned(), "2".to_owned()),
    ]);
    let parent: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Zmq)
            .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
            .labels(report.clone())
            .discovered_labels(report)
            .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
            .build(),
    );
    let id = registry
        .register(Arc::clone(&parent))
        .expect("registers parent");
    assert_eq!(parent.revision(), 0);

    let (reached_rx, resume_tx) = registry.arm_before_reap_lock_pause();
    let ranks = thread::scope(|scope| {
        let failed_remove = scope.spawn(|| registry.remove_if(&id, |_| false));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("failed remove_if reaches lock cleanup");

        let ranks = registry
            .expand_connected_zmq_ranks(&id, 0, &parent)
            .expect("expands ranks while cleanup is paused");
        assert_eq!(ranks.len(), 2);

        resume_tx.send(()).expect("resumes lock cleanup");
        assert!(failed_remove.join().expect("cleanup finished").is_none());
        ranks
    });

    assert!(
        registry.worker_mutation_locks.contains_key(&id),
        "cleanup must preserve the floor-1 lock for the reserved ZMQ parent"
    );
    let fresh: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .build(),
    );
    assert_eq!(registry.register(Arc::clone(&fresh)), Some(id.clone()));
    assert_eq!(
        fresh.revision(),
        1,
        "re-registered reserved parent must advance past predecessor revision 0"
    );
    assert!(
        registry.connected(&id, 0).is_none(),
        "stale predecessor revision-0 handshake must be rejected after re-registration"
    );
    assert_eq!(fresh.status(), WorkerStatus::Pending);

    assert!(registry.remove(&id).is_some());
    for (rank_id, _) in ranks {
        assert!(registry.remove(&rank_id).is_some());
    }
    assert!(registry.worker_mutation_locks.is_empty());
}

#[cfg(feature = "workflow")]
#[tokio::test]
async fn reregistering_runtimeless_zmq_wrapper_propagates_floor_to_connect_driver() {
    use std::{collections::HashMap, time::Duration};

    use crate::{
        health::port::HealthSink,
        identity::basic::ZmqRankDiscovery,
        registry::event::WorkerSignal,
        test_support::{without_runtime_state, CountingConnector, ScriptedAnswers},
    };

    let registry = WorkerRegistry::new();
    let base_url = "ipc:///tmp/zmq-runtimeless-reregister.ipc";
    let report = HashMap::from([
        ("max_num_seqs".to_owned(), "8".to_owned()),
        ("attn_dp_size".to_owned(), "2".to_owned()),
    ]);
    let parent: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Zmq)
            .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
            .labels(report.clone())
            .discovered_labels(report)
            .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
            .build(),
    );
    let id = registry
        .register(Arc::clone(&parent))
        .expect("registers parent");
    let ranks = registry
        .expand_connected_zmq_ranks(&id, 0, &parent)
        .expect("expands ranks");
    assert_eq!(ranks.len(), 2);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let inner: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(base_url)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .engine_connector(Arc::new(CountingConnector::default()))
            .connect_signal_tx(tx)
            .build(),
    );
    let wrapped = without_runtime_state(Arc::clone(&inner));
    assert_eq!(registry.register(Arc::clone(&wrapped)), Some(id.clone()));
    assert!(wrapped.runtime_state().is_none());
    assert_eq!(wrapped.revision(), 0);
    assert_eq!(wrapped.status(), WorkerStatus::Pending);

    // Trigger the inner ZMQ handshake driver and collect its WorkerConnected signal.
    let _ = wrapped.engine_connection().await;
    let signal = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .expect("handshake signal arrives")
        .expect("channel stays open");
    let connected = match signal {
        WorkerSignal::Connected(connected) => connected,
        other @ WorkerSignal::LivenessMoved { .. } => {
            panic!("expected Connected signal, got {other:?}")
        }
    };
    assert_eq!(
        connected.revision, 1,
        "re-registered runtime-less ZMQ wrapper must propagate floor 1 to its handshake driver"
    );
    assert!(
        registry.connected(&id, 0).is_none(),
        "stale predecessor revision-0 handshake must still be rejected"
    );
    assert_eq!(
        registry.connected(&id, connected.revision),
        Some((WorkerStatus::Pending, WorkerStatus::Ready)),
        "wrapper's own handshake signal at assigned floor must promote it from Pending to Ready"
    );
    assert_eq!(wrapped.status(), WorkerStatus::Ready);

    wrapped.signal_connected();
    let direct = match rx.try_recv().expect("direct signal_connected sent") {
        WorkerSignal::Connected(connected) => connected,
        other @ WorkerSignal::LivenessMoved { .. } => {
            panic!("expected Connected signal, got {other:?}")
        }
    };
    assert_eq!(direct.revision, 1);

    assert!(registry.remove(&id).is_some());
    for (rank_id, _) in ranks {
        assert!(registry.remove(&rank_id).is_some());
    }
}

#[cfg(feature = "workflow")]
#[test]
fn opaque_replacement_of_draining_worker_is_rejected_and_preserves_drain_mark() {
    use crate::{identity::basic::BasicWorker, test_support::without_runtime_state};

    let registry = WorkerRegistry::new();
    let url = "http://127.0.0.1:9789";
    let w0 = ready_worker(url, "m");
    let id = registry.register(Arc::clone(&w0)).expect("register w0");
    assert_eq!(w0.revision(), 0);
    assert_eq!(
        registry.transition_status(&id, WorkerStatus::Draining),
        Some((WorkerStatus::Ready, WorkerStatus::Draining))
    );

    let w1 = without_runtime_state(ready_worker(url, "m"));
    assert!(
        !registry.replace(&id, Arc::clone(&w1)),
        "opaque replacement that cannot inherit draining state must be rejected"
    );
    let standing = registry.get(&id).expect("w0 still standing");
    assert!(Arc::ptr_eq(&standing, &w0));
    assert_eq!(standing.status(), WorkerStatus::Draining);

    // `register_or_replace` with a non-inheriting replacement must not loop when rejected.
    assert_eq!(registry.register_or_replace(Arc::clone(&w1)), id);
    assert!(Arc::ptr_eq(&registry.get(&id).expect("still w0"), &w0));

    // A BasicWorker PATCH preserves both Draining and the original drained_at == 0 mark.
    let w2 = ready_worker(url, "m");
    assert!(registry.replace_claiming_local(&id, Arc::clone(&w2), 0));
    assert_eq!(w2.status(), WorkerStatus::Draining);
    let w2_basic = w2.as_any().downcast_ref::<BasicWorker>().expect("basic");
    assert_eq!(
        w2_basic.drained_at(),
        0,
        "draining worker must keep its original revision-0 drain mark"
    );
    let removed = registry.remove_if_with_revision(&id, |worker, revision| {
        revision == 0
            || (worker.status() == WorkerStatus::Draining
                && worker
                    .as_any()
                    .downcast_ref::<BasicWorker>()
                    .is_none_or(|basic| basic.drained_at() == 0))
    });
    assert!(removed.is_some());
    assert!(registry.get(&id).is_none());

    // Explicit `clear_drain: true` upsert still admits a runtime-less replacement.
    let w3 = ready_worker(url, "m");
    let id3 = registry.register(Arc::clone(&w3)).expect("register w3");
    assert_eq!(
        registry.transition_status(&id3, WorkerStatus::Draining),
        Some((WorkerStatus::Ready, WorkerStatus::Draining))
    );
    let w4 = without_runtime_state(ready_worker(url, "m"));
    assert_eq!(
        registry.register_or_replace_clearing_drain(Arc::clone(&w4)),
        id3
    );
    assert!(Arc::ptr_eq(&registry.get(&id3).expect("w4 installed"), &w4));
}
