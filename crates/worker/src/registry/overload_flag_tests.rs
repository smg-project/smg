use std::thread;

use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::test_support::{ready_worker, BasicWorkerBuilder, WorkerRegistry};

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
    use std::sync::atomic::AtomicUsize;

    use crate::test_support::count_worker_reads;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _local = metrics::set_default_local_recorder(&recorder);
    let registry = WorkerRegistry::new();
    let reads = Arc::new(AtomicUsize::new(0));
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
        count_worker_reads(worker, Arc::clone(&reads))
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
        .register(count_worker_reads(Arc::clone(&inner), Arc::clone(&reads)))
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
