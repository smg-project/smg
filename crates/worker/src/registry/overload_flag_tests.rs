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

    use crate::{
        connection::engine::EngineConnection,
        health::resilience::ResolvedResilience,
        identity::{error::WorkerResult, metadata::WorkerMetadata},
    };

    #[derive(Debug)]
    struct CountingOverloadWorker {
        inner: Arc<dyn Worker>,
        reads: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Worker for CountingOverloadWorker {
        fn as_any(&self) -> &dyn std::any::Any {
            self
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
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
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
        fn is_overloaded(&self) -> bool {
            self.reads.fetch_add(1, Ordering::Relaxed);
            true
        }
    }

    let registry = WorkerRegistry::new();
    let reads = Arc::new(AtomicUsize::new(0));
    let wrap = |url: &str| -> Arc<dyn Worker> {
        Arc::new(CountingOverloadWorker {
            inner: ready_worker(url, "m"),
            reads: Arc::clone(&reads),
        })
    };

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
