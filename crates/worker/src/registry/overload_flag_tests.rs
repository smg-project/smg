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
