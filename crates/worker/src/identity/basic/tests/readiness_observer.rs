use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Weak,
    },
    thread,
    time::Duration,
};

use parking_lot::Mutex;

use super::*;
use crate::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    model_card::ModelCard,
    registry::{Generation, RoutingSnapshot, WorkerRegistry},
    runtime::{
        PoolRoutingSummary, PublishedRouting, ReadinessObserverGuard, WorkerReadinessObserver,
        WorkerRuntime, AVAILABLE_CODE, CIRCUIT_OPEN_CODE,
    },
    test_support::{no_health_check, BasicWorkerBuilder},
    worker::WorkerStatus,
};

#[derive(Debug)]
struct WorkerSpy {
    worker: Arc<BasicWorker>,
    calls: AtomicUsize,
    observed_ready: Mutex<Vec<bool>>,
}

impl WorkerSpy {
    fn new(worker: &Arc<BasicWorker>) -> Arc<Self> {
        Arc::new(Self {
            worker: Arc::clone(worker),
            calls: AtomicUsize::new(0),
            observed_ready: Mutex::new(Vec::new()),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn take_observed(&self) -> Vec<bool> {
        std::mem::take(&mut *self.observed_ready.lock())
    }
}

impl WorkerReadinessObserver for WorkerSpy {
    fn on_readiness_changed(&self) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let ready = self.worker.routing_state().eligible_ignoring_overload();
        self.observed_ready.lock().push(ready);
    }
}

fn worker_with_breaker(url: &str, timeout: Duration) -> Arc<BasicWorker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: timeout,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    )
}

#[test]
fn basic_worker_readiness_observer_fires_on_status_transitions_and_skips_overload_toggles() {
    let worker = worker_with_breaker("http://status-obs:8000", Duration::from_secs(60));
    let rt = worker.runtime_state().expect("basic worker runtime");
    let spy = WorkerSpy::new(&worker);
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    worker.set_status(WorkerStatus::Draining);
    assert_eq!(spy.calls(), 1);
    assert_eq!(spy.take_observed(), vec![false]);

    worker.set_status(WorkerStatus::NotReady);
    worker.set_status(WorkerStatus::Failed);
    worker.set_status(WorkerStatus::Pending);
    assert_eq!(spy.calls(), 1);

    worker.set_status(WorkerStatus::Ready);
    assert_eq!(spy.calls(), 2);
    assert_eq!(spy.take_observed(), vec![true]);

    assert!(worker.set_overloaded(true));
    assert!(worker.set_overloaded(false));
    worker.republish_state();
    assert_eq!(spy.calls(), 2);

    worker.set_status(WorkerStatus::NotReady);
    worker.set_status(WorkerStatus::Ready);
    assert_eq!(spy.calls(), 4);
    assert_eq!(spy.take_observed(), vec![false, true]);

    let pending = Arc::new(BasicWorkerBuilder::new("http://pending-obs:8000").build());
    let pending_rt = pending.runtime_state().expect("basic worker runtime");
    let pending_spy = WorkerSpy::new(&pending);
    let _pending_guard = pending_rt
        .register_readiness_observer(Arc::clone(&pending_spy) as Arc<dyn WorkerReadinessObserver>);

    pending.set_status(WorkerStatus::Pending);
    pending.set_status(WorkerStatus::NotReady);
    assert_eq!(pending_spy.calls(), 0);

    pending.set_status(WorkerStatus::Ready);
    assert_eq!(pending_spy.calls(), 1);
    assert_eq!(pending_spy.take_observed(), vec![true]);
}

#[test]
fn basic_worker_readiness_observer_fires_on_circuit_breaker_transitions() {
    let worker = worker_with_breaker("http://cb-obs:8000", Duration::from_secs(60));
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime_state().expect("basic worker runtime");
    let spy = WorkerSpy::new(&worker);
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    worker.record_circuit_breaker_outcome(false);
    assert_eq!(spy.calls(), 1);
    assert_eq!(spy.take_observed(), vec![false]);

    worker.reset_circuit_breaker();
    assert_eq!(spy.calls(), 2);
    assert_eq!(spy.take_observed(), vec![true]);

    worker.record_circuit_breaker_outcome(false);
    assert_eq!(spy.calls(), 3);
    assert!(worker.readmit_circuit_breaker());
    assert_eq!(spy.calls(), 4);
    assert_eq!(spy.take_observed(), vec![false, true]);

    worker.reset_circuit_breaker();
    assert!(worker.set_overloaded(true));
    assert_eq!(spy.calls(), 4);

    worker.record_circuit_breaker_outcome(false);
    assert_eq!(spy.calls(), 5);
    assert_eq!(spy.take_observed(), vec![false]);

    worker.reset_circuit_breaker();
    assert_eq!(spy.calls(), 6);
    assert_eq!(spy.take_observed(), vec![true]);

    let zero_timeout = worker_with_breaker("http://cb-zero:8000", Duration::ZERO);
    zero_timeout.set_status(WorkerStatus::Ready);
    let zero_rt = zero_timeout.runtime_state().expect("basic worker runtime");

    #[derive(Debug, Default)]
    struct CountOnly(AtomicUsize);
    impl WorkerReadinessObserver for CountOnly {
        fn on_readiness_changed(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let count = Arc::new(CountOnly::default());
    let _zero_guard =
        zero_rt.register_readiness_observer(Arc::clone(&count) as Arc<dyn WorkerReadinessObserver>);

    zero_timeout.record_circuit_breaker_outcome(false);
    assert_eq!(count.0.load(Ordering::SeqCst), 1);
    assert_eq!(zero_timeout.circuit_breaker_state(), CircuitState::HalfOpen);
    assert_eq!(count.0.load(Ordering::SeqCst), 2);
}

#[test]
fn basic_worker_readiness_observer_fires_on_stall_transitions_including_while_overloaded() {
    let worker = worker_with_breaker("http://stall-obs:8000", Duration::from_secs(60));
    worker.set_status(WorkerStatus::Ready);
    let rt = worker.runtime_state().expect("basic worker runtime");
    let spy = WorkerSpy::new(&worker);
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    assert_eq!(spy.calls(), 1);
    assert_eq!(spy.take_observed(), vec![false]);

    assert!(worker.set_stall(Some(StallReason::Wedged)));
    assert_eq!(spy.calls(), 1);

    assert!(worker.set_stall(None));
    assert_eq!(spy.calls(), 2);
    assert_eq!(spy.take_observed(), vec![true]);

    assert!(worker.set_overloaded(true));
    assert_eq!(spy.calls(), 2);

    assert!(worker.set_stall(Some(StallReason::Wedged)));
    assert_eq!(spy.calls(), 3);
    assert_eq!(spy.take_observed(), vec![false]);

    assert!(worker.set_overloaded(false));
    assert!(worker.set_overloaded(true));
    assert_eq!(spy.calls(), 3);

    assert!(worker.set_stall(None));
    assert_eq!(spy.calls(), 4);
    assert_eq!(spy.take_observed(), vec![true]);
}

#[test]
fn basic_worker_readiness_observer_callback_allows_reentrant_reads_writes_and_unregister_without_deadlock(
) {
    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker = worker_with_breaker("http://reentrant-obs:8000", Duration::ZERO);
        worker.set_status(WorkerStatus::Ready);
        let rt = worker.runtime_state().expect("basic worker runtime");
        let summary = PoolRoutingSummary::from_runtimes(&[Arc::clone(&rt)]);

        #[derive(Debug)]
        struct ReentrantBreaker {
            worker: Arc<BasicWorker>,
            rt: Arc<WorkerRuntime>,
            summary: Arc<PoolRoutingSummary>,
            calls: AtomicUsize,
        }

        impl WorkerReadinessObserver for ReentrantBreaker {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _lock = self.rt.lock_routing_summaries_for_test();
                drop(_lock);
                assert!(self.summary.try_snapshot().is_some());
                let _ = self.worker.routing_state();
            }
        }

        let obs = Arc::new(ReentrantBreaker {
            worker: Arc::clone(&worker),
            rt: Arc::clone(&rt),
            summary: Arc::clone(&summary),
            calls: AtomicUsize::new(0),
        });
        let guard =
            rt.register_readiness_observer(Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>);

        worker.record_circuit_breaker_outcome(false);
        assert_eq!(obs.calls.load(Ordering::SeqCst), 2);
        assert!(worker.routing_state().eligible_ignoring_overload());
        assert_eq!(
            summary
                .try_snapshot()
                .expect("quiescent summary")
                .count(PublishedRouting::Available),
            1
        );
        drop(guard);

        #[derive(Debug)]
        struct ReentrantWriter {
            worker: Arc<BasicWorker>,
            guard: Mutex<Option<ReadinessObserverGuard>>,
            calls: AtomicUsize,
        }

        impl WorkerReadinessObserver for ReentrantWriter {
            fn on_readiness_changed(&self) {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    drop(self.guard.lock().take());
                    self.worker.set_status(WorkerStatus::Ready);
                }
            }
        }

        let writer = Arc::new(ReentrantWriter {
            worker: Arc::clone(&worker),
            guard: Mutex::new(None),
            calls: AtomicUsize::new(0),
        });
        let wguard =
            rt.register_readiness_observer(Arc::clone(&writer) as Arc<dyn WorkerReadinessObserver>);
        *writer.guard.lock() = Some(wguard);

        worker.set_status(WorkerStatus::Draining);
        assert_eq!(writer.calls.load(Ordering::SeqCst), 1);
        assert_eq!(worker.status(), WorkerStatus::Ready);

        let replacement = worker_with_breaker("http://reentrant-obs:8000", Duration::from_secs(60));
        assert!(replacement.inherit_shared_state_from(worker.as_ref()));
        worker.abort_background_tasks();

        let rep_spy = WorkerSpy::new(&replacement);
        let _rep_guard = replacement
            .runtime_state()
            .expect("replacement runtime")
            .register_readiness_observer(Arc::clone(&rep_spy) as Arc<dyn WorkerReadinessObserver>);

        worker.set_status(WorkerStatus::Draining);
        assert_eq!(rep_spy.calls(), 2);
        assert_eq!(rep_spy.take_observed(), vec![false, false]);

        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(5)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "reentrant BasicWorker readiness observer deadlocked"
    );
    handle.join().expect("reentrant test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_survives_same_url_replacement_and_concurrent_observers() {
    let original = worker_with_breaker("http://replace-obs:8000", Duration::from_secs(60));
    original.set_status(WorkerStatus::Ready);
    let rt = original.runtime_state().expect("basic worker runtime");

    let spy_a = WorkerSpy::new(&original);
    let spy_b = WorkerSpy::new(&original);
    let guard_a =
        rt.register_readiness_observer(Arc::clone(&spy_a) as Arc<dyn WorkerReadinessObserver>);
    let guard_b =
        rt.register_readiness_observer(Arc::clone(&spy_b) as Arc<dyn WorkerReadinessObserver>);

    let replacement = worker_with_breaker("http://replace-obs:8000", Duration::from_secs(60));
    assert!(replacement.inherit_shared_state_from(original.as_ref()));
    original.abort_background_tasks();

    replacement.set_status(WorkerStatus::Draining);
    assert_eq!(spy_a.calls(), 1);
    assert_eq!(spy_b.calls(), 1);

    drop(guard_a);
    replacement.set_status(WorkerStatus::Ready);
    assert_eq!(spy_a.calls(), 1);
    assert_eq!(spy_b.calls(), 2);

    drop(guard_b);
    replacement.set_status(WorkerStatus::NotReady);
    assert_eq!(spy_b.calls(), 2);
}

#[test]
fn basic_worker_readiness_observer_publish_helpers_defer_past_publish_lock() {
    const DRAINING_CODE: u8 = 5;

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker = worker_with_breaker("http://pub-lock-obs:8000", Duration::ZERO);
        worker.set_status(WorkerStatus::Ready);
        let rt = worker.runtime_state().expect("basic worker runtime");
        let spy = WorkerSpy::new(&worker);
        let guard_obs =
            rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

        let lock = rt.publish_lock();
        rt.mark_published_stale();
        assert_eq!(spy.calls(), 0);
        drop(lock);
        assert_eq!(spy.calls(), 2);
        assert_eq!(spy.take_observed(), vec![true, true]);

        let lock = rt.publish_lock();
        assert_eq!(rt.swap_published_state(CIRCUIT_OPEN_CODE), AVAILABLE_CODE);
        assert_eq!(spy.calls(), 2);
        drop(lock);
        assert_eq!(spy.calls(), 4);
        assert_eq!(spy.take_observed(), vec![true, true]);

        rt.with_publish_lock(|| rt.mark_published_stale());
        assert_eq!(spy.calls(), 6);
        assert_eq!(spy.take_observed(), vec![true, true]);

        assert_eq!(
            rt.with_publish_lock(|| rt.swap_published_state(CIRCUIT_OPEN_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(spy.calls(), 8);
        assert_eq!(spy.take_observed(), vec![true, true]);
        drop(guard_obs);

        #[derive(Debug)]
        struct ReentrantSetStatus {
            worker: Arc<BasicWorker>,
            calls: AtomicUsize,
        }
        impl WorkerReadinessObserver for ReentrantSetStatus {
            fn on_readiness_changed(&self) {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    self.worker.set_status(WorkerStatus::Ready);
                }
            }
        }

        let writer = Arc::new(ReentrantSetStatus {
            worker: Arc::clone(&worker),
            calls: AtomicUsize::new(0),
        });
        let _writer_guard =
            rt.register_readiness_observer(Arc::clone(&writer) as Arc<dyn WorkerReadinessObserver>);

        let lock = rt.publish_lock();
        assert_eq!(rt.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
        assert_eq!(writer.calls.load(Ordering::SeqCst), 0);
        drop(lock);
        assert_eq!(writer.calls.load(Ordering::SeqCst), 2);
        assert_eq!(worker.status(), WorkerStatus::Ready);
        assert!(worker.routing_state().eligible_ignoring_overload());

        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "publish helper under publish_lock deadlocked reentrant observer"
    );
    handle.join().expect("publish helper test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_defers_past_registry_mutation_lock() {
    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let worker = worker_with_breaker("http://reg-lock-obs:8000", Duration::from_secs(60));
        worker.set_status(WorkerStatus::Ready);
        let worker_dyn: Arc<dyn Worker> = Arc::clone(&worker) as Arc<dyn Worker>;
        let id = registry
            .register(Arc::clone(&worker_dyn))
            .expect("register worker");
        let rt = worker.runtime_state().expect("basic worker runtime");

        #[derive(Debug)]
        struct RegistrySpy {
            registry: Arc<WorkerRegistry<RoutingSnapshot>>,
            worker: Arc<dyn Worker>,
            calls: AtomicUsize,
            observed: Mutex<Vec<Option<bool>>>,
        }
        impl WorkerReadinessObserver for RegistrySpy {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let ready = self.registry.with_current_worker(&self.worker, || {
                    self.worker.routing_state().eligible_ignoring_overload()
                });
                self.observed.lock().push(ready);
            }
        }

        let spy = Arc::new(RegistrySpy {
            registry: Arc::clone(&registry),
            worker: Arc::clone(&worker_dyn),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let spy_guard =
            rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Draining),
            Some((WorkerStatus::Ready, WorkerStatus::Draining))
        );
        assert_eq!(spy.calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::mem::take(&mut *spy.observed.lock()), vec![Some(false)]);

        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Ready),
            Some((WorkerStatus::Draining, WorkerStatus::Ready))
        );
        assert_eq!(spy.calls.load(Ordering::SeqCst), 2);
        assert_eq!(std::mem::take(&mut *spy.observed.lock()), vec![Some(true)]);
        drop(spy_guard);

        #[derive(Debug)]
        struct ReentrantOverload {
            registry: Arc<WorkerRegistry<RoutingSnapshot>>,
            worker: Arc<dyn Worker>,
            calls: AtomicUsize,
        }
        impl WorkerReadinessObserver for ReentrantOverload {
            fn on_readiness_changed(&self) {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    let _ = self.registry.set_worker_overloaded(&self.worker, false);
                }
            }
        }

        let ov = Arc::new(ReentrantOverload {
            registry: Arc::clone(&registry),
            worker: Arc::clone(&worker_dyn),
            calls: AtomicUsize::new(0),
        });
        let lock = rt.publish_lock();
        rt.mark_published_stale();
        drop(lock);
        let ov_guard =
            rt.register_readiness_observer(Arc::clone(&ov) as Arc<dyn WorkerReadinessObserver>);
        assert!(registry.set_worker_overloaded(&worker_dyn, true));
        assert_eq!(ov.calls.load(Ordering::SeqCst), 1);
        assert!(!worker.is_overloaded());
        drop(ov_guard);

        #[derive(Debug)]
        struct ReentrantTransition {
            registry: Arc<WorkerRegistry<RoutingSnapshot>>,
            id: crate::registry::WorkerId,
            calls: AtomicUsize,
        }
        impl WorkerReadinessObserver for ReentrantTransition {
            fn on_readiness_changed(&self) {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    let _ = self
                        .registry
                        .transition_status(&self.id, WorkerStatus::Ready);
                }
            }
        }

        let trans = Arc::new(ReentrantTransition {
            registry: Arc::clone(&registry),
            id: id.clone(),
            calls: AtomicUsize::new(0),
        });
        let trans_guard =
            rt.register_readiness_observer(Arc::clone(&trans) as Arc<dyn WorkerReadinessObserver>);
        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Draining),
            Some((WorkerStatus::Ready, WorkerStatus::Draining))
        );
        assert_eq!(trans.calls.load(Ordering::SeqCst), 2);
        assert_eq!(worker.status(), WorkerStatus::Ready);
        drop(trans_guard);

        let spy_replace = Arc::new(RegistrySpy {
            registry: Arc::clone(&registry),
            worker: Arc::clone(&worker_dyn),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let rep_guard = rt.register_readiness_observer(
            Arc::clone(&spy_replace) as Arc<dyn WorkerReadinessObserver>
        );
        let replacement = worker_with_breaker("http://reg-lock-obs:8000", Duration::from_secs(60));
        let replacement_dyn: Arc<dyn Worker> = Arc::clone(&replacement) as Arc<dyn Worker>;
        assert_eq!(
            registry.register_or_replace_starting_anew(Arc::clone(&replacement_dyn), true),
            id
        );
        assert_eq!(spy_replace.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::mem::take(&mut *spy_replace.observed.lock()),
            vec![None]
        );
        drop(rep_guard);

        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Ready),
            Some((WorkerStatus::Pending, WorkerStatus::Ready))
        );
        let spy_remove = Arc::new(RegistrySpy {
            registry: Arc::clone(&registry),
            worker: Arc::clone(&replacement_dyn),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let _rem_guard = rt.register_readiness_observer(
            Arc::clone(&spy_remove) as Arc<dyn WorkerReadinessObserver>
        );
        assert!(registry.remove(&id).is_some());
        assert_eq!(spy_remove.calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::mem::take(&mut *spy_remove.observed.lock()), vec![None]);

        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "registry-originated readiness callback deadlocked on registry lock"
    );
    handle
        .join()
        .expect("registry reentrant test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_recovers_after_retired_worker_stale_stall() {
    let original = worker_with_breaker("http://stale-recover-obs:8000", Duration::from_secs(60));
    original.set_status(WorkerStatus::Ready);
    let rt = original.runtime_state().expect("basic worker runtime");
    let spy = WorkerSpy::new(&original);
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let replacement = worker_with_breaker("http://stale-recover-obs:8000", Duration::from_secs(60));
    assert!(replacement.inherit_shared_state_from(original.as_ref()));
    original.abort_background_tasks();

    assert!(original.set_stall(Some(StallReason::Wedged)));
    assert_eq!(spy.calls(), 1);
    assert_eq!(spy.take_observed(), vec![false]);

    assert!(replacement.set_stall(None));
    assert_eq!(spy.calls(), 2);
    assert_eq!(spy.take_observed(), vec![true]);

    assert!(replacement.set_overloaded(true));
    assert!(replacement.set_overloaded(false));
    assert_eq!(spy.calls(), 2);
}

#[test]
fn basic_worker_readiness_observer_does_not_recurse_across_different_breaker_replacement() {
    #[derive(Debug)]
    struct BoundedSpy {
        worker: Arc<BasicWorker>,
        calls: AtomicUsize,
        observed: Mutex<Vec<bool>>,
    }

    impl WorkerReadinessObserver for BoundedSpy {
        fn on_readiness_changed(&self) {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            assert!(
                n < 8,
                "retired and current readiness observers recursed across replacement"
            );
            let ready = self.worker.routing_state().eligible_ignoring_overload();
            self.observed.lock().push(ready);
        }
    }

    let original = worker_with_breaker("http://diff-cb-obs:8000", Duration::from_secs(60));
    original.set_status(WorkerStatus::Ready);
    let rt = original.runtime_state().expect("basic worker runtime");

    let replacement = Arc::new(
        BasicWorkerBuilder::new("http://diff-cb-obs:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                timeout_duration: Duration::from_secs(60),
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    assert!(replacement.inherit_shared_state_from(original.as_ref()));
    original.abort_background_tasks();

    let orig_spy = Arc::new(BoundedSpy {
        worker: Arc::clone(&original),
        calls: AtomicUsize::new(0),
        observed: Mutex::new(Vec::new()),
    });
    let curr_spy = Arc::new(BoundedSpy {
        worker: Arc::clone(&replacement),
        calls: AtomicUsize::new(0),
        observed: Mutex::new(Vec::new()),
    });
    let _g_orig =
        rt.register_readiness_observer(Arc::clone(&orig_spy) as Arc<dyn WorkerReadinessObserver>);
    let _g_curr =
        rt.register_readiness_observer(Arc::clone(&curr_spy) as Arc<dyn WorkerReadinessObserver>);

    replacement.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    assert_eq!(orig_spy.calls.load(Ordering::SeqCst), 1);
    assert_eq!(curr_spy.calls.load(Ordering::SeqCst), 1);
    assert_eq!(std::mem::take(&mut *curr_spy.observed.lock()), vec![false]);
    assert_eq!(rt.published_state(), CIRCUIT_OPEN_CODE);

    assert!(original.set_stall(Some(StallReason::Wedged)));
    assert_eq!(rt.published_state() & 0x80, 0);
    assert!(replacement.set_stall(None));

    replacement.reset_circuit_breaker();
    assert_eq!(curr_spy.observed.lock().last().copied(), Some(true));
    assert_eq!(rt.published_state(), AVAILABLE_CODE);
}

#[test]
fn basic_worker_readiness_observer_preserves_multiple_transitions_in_registry_scope() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = worker_with_breaker("http://multi-trans-obs:8000", Duration::from_secs(60));
    worker.set_status(WorkerStatus::Ready);
    let worker_dyn: Arc<dyn Worker> = Arc::clone(&worker) as Arc<dyn Worker>;
    registry
        .register(Arc::clone(&worker_dyn))
        .expect("register worker");
    let rt = worker.runtime_state().expect("basic worker runtime");
    let spy = WorkerSpy::new(&worker);
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let res = registry.with_current_worker(&worker_dyn, || {
        assert!(worker.set_stall(Some(StallReason::Wedged)));
        assert!(worker.set_stall(None));
        assert_eq!(spy.calls(), 0);
    });
    assert!(res.is_some());
    assert_eq!(spy.calls(), 2);
    assert_eq!(spy.take_observed(), vec![true, true]);
}

#[test]
fn basic_worker_readiness_observer_drains_committed_notifications_when_registry_unwinds() {
    thread_local! {
        static PANIC_GEN: Cell<bool> = const { Cell::new(false) };
    }

    #[derive(Debug)]
    struct PanickingGen(Arc<[Arc<dyn Worker>]>);

    impl Generation for PanickingGen {
        fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
            assert!(
                !PANIC_GEN.replace(false),
                "injected generation build failure"
            );
            Self(members)
        }

        fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
            &self.0
        }
    }

    #[derive(Debug)]
    struct PanickingObserver;

    impl WorkerReadinessObserver for PanickingObserver {
        fn on_readiness_changed(&self) {
            panic!("secondary callback panic");
        }
    }

    #[derive(Debug)]
    struct UnwindSpy {
        registry: Arc<WorkerRegistry<PanickingGen>>,
        worker: Arc<dyn Worker>,
        calls: AtomicUsize,
        observed: Mutex<Vec<bool>>,
    }

    impl WorkerReadinessObserver for UnwindSpy {
        fn on_readiness_changed(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = self.registry.with_current_worker(&self.worker, || ());
            self.observed
                .lock()
                .push(self.worker.routing_state().eligible_ignoring_overload());
        }
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let registry = Arc::new(WorkerRegistry::<PanickingGen>::new());
        let worker = Arc::new(
            BasicWorkerBuilder::new("http://unwind-obs:8000")
                .health_config(no_health_check())
                .model(ModelCard::new("m-unwind"))
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        let worker_dyn: Arc<dyn Worker> = Arc::clone(&worker) as Arc<dyn Worker>;
        let id = registry
            .register(Arc::clone(&worker_dyn))
            .expect("register worker");
        let rt = worker.runtime_state().expect("basic worker runtime");

        let spy = Arc::new(UnwindSpy {
            registry: Arc::clone(&registry),
            worker: Arc::clone(&worker_dyn),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let _panic_guard = rt.register_readiness_observer(
            Arc::new(PanickingObserver) as Arc<dyn WorkerReadinessObserver>
        );
        let _spy_guard =
            rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

        PANIC_GEN.set(true);
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| registry.remove(&id)))
            .expect_err("remove generation build must unwind");
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .expect("original panic payload");
        assert_eq!(msg, "injected generation build failure");
        assert_eq!(spy.calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::mem::take(&mut *spy.observed.lock()), vec![false]);

        let worker2 = worker_with_breaker("http://unwind-pub-obs:8000", Duration::from_secs(60));
        worker2.set_status(WorkerStatus::Ready);
        let rt2 = worker2.runtime_state().expect("basic worker runtime");
        let spy2 = WorkerSpy::new(&worker2);
        let _g2 =
            rt2.register_readiness_observer(Arc::clone(&spy2) as Arc<dyn WorkerReadinessObserver>);
        let err2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt2.with_publish_lock(|| {
                rt2.swap_published_state(5);
                panic!("publish scope failure");
            });
        }))
        .expect_err("with_publish_lock closure must unwind");
        assert_eq!(
            err2.downcast_ref::<&str>().copied(),
            Some("publish scope failure")
        );
        assert_eq!(spy2.calls(), 1);
        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "unwinding readiness drain deadlocked on registry or publish lock"
    );
    handle.join().expect("unwind drain test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_serializes_nested_publishes_without_self_deadlock() {
    #[derive(Debug)]
    struct LockingSpy {
        worker: Arc<BasicWorker>,
        state: Mutex<Vec<bool>>,
    }

    impl WorkerReadinessObserver for LockingSpy {
        fn on_readiness_changed(&self) {
            let mut observed = self.state.lock();
            let ready = self.worker.routing_state().eligible_ignoring_overload();
            observed.push(ready);
        }
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker = worker_with_breaker("http://locked-obs:8000", Duration::from_secs(60));
        worker.set_status(WorkerStatus::Ready);
        let rt = worker.runtime_state().expect("basic worker runtime");
        let spy = Arc::new(LockingSpy {
            worker: Arc::clone(&worker),
            state: Mutex::new(Vec::new()),
        });
        let _guard =
            rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

        rt.with_publish_lock(|| rt.mark_published_stale());
        assert_eq!(*spy.state.lock(), vec![true, true]);
        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "locked readiness observer deadlocked on nested stale republish"
    );
    handle
        .join()
        .expect("serialized observer test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_nested_with_publish_lock_does_not_deadlock() {
    const DRAINING_CODE: u8 = 5;

    #[derive(Debug)]
    struct ReadOuterSpy {
        outer: Arc<BasicWorker>,
        calls: AtomicUsize,
        observed: Mutex<Vec<bool>>,
    }

    impl WorkerReadinessObserver for ReadOuterSpy {
        fn on_readiness_changed(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.observed
                .lock()
                .push(self.outer.routing_state().eligible_ignoring_overload());
        }
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker_a = worker_with_breaker("http://nested-a:8000", Duration::from_secs(60));
        let worker_b = worker_with_breaker("http://nested-b:8000", Duration::from_secs(60));
        worker_a.set_status(WorkerStatus::Ready);
        worker_b.set_status(WorkerStatus::Ready);
        let rt_a = worker_a.runtime_state().expect("worker A runtime");
        let rt_b = worker_b.runtime_state().expect("worker B runtime");

        let spy_a = WorkerSpy::new(&worker_a);
        let spy_b = Arc::new(ReadOuterSpy {
            outer: Arc::clone(&worker_a),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let _guard_a = rt_a
            .register_readiness_observer(Arc::clone(&spy_a) as Arc<dyn WorkerReadinessObserver>);
        let _guard_b = rt_b
            .register_readiness_observer(Arc::clone(&spy_b) as Arc<dyn WorkerReadinessObserver>);

        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt_a.with_publish_lock(|| {
                rt_a.mark_published_stale();
                rt_b.with_publish_lock(|| {
                    let _ = rt_b.swap_published_state(DRAINING_CODE);
                    panic!("inner publish panic");
                });
            });
        }))
        .expect_err("inner with_publish_lock must unwind");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("inner publish panic")
        );
        assert_eq!(spy_b.calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::mem::take(&mut *spy_b.observed.lock()), vec![true]);
        assert_eq!(spy_a.calls(), 2);
        assert_eq!(spy_a.take_observed(), vec![true, true]);

        rt_a.with_publish_lock(|| {
            rt_a.mark_published_stale();
            rt_b.with_publish_lock(|| {
                let _ = rt_b.swap_published_state(AVAILABLE_CODE);
            });
        });
        assert_eq!(spy_b.calls.load(Ordering::SeqCst), 2);
        assert_eq!(std::mem::take(&mut *spy_b.observed.lock()), vec![true]);
        assert_eq!(spy_a.calls(), 4);
        assert_eq!(spy_a.take_observed(), vec![true, true]);
        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "nested with_publish_lock deadlocked on outer worker publish_lock"
    );
    handle
        .join()
        .expect("nested with_publish_lock test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_cutoff_skips_observer_registered_after_transition() {
    #[derive(Debug, Default)]
    struct Counter(AtomicUsize);

    impl WorkerReadinessObserver for Counter {
        fn on_readiness_changed(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct ReregisteringObserver {
        worker: Arc<BasicWorker>,
        rt: Arc<WorkerRuntime>,
        weak: Weak<Self>,
        guard: Mutex<Option<ReadinessObserverGuard>>,
        calls: AtomicUsize,
    }

    impl WorkerReadinessObserver for ReregisteringObserver {
        fn on_readiness_changed(&self) {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            assert!(n < 4, "re-registered observer looped on its own transition");
            if n == 0 {
                drop(self.guard.lock().take());
                assert!(self.worker.set_stall(None));
                let next = self
                    .rt
                    .register_readiness_observer(self.weak.upgrade().expect("observer alive"));
                *self.guard.lock() = Some(next);
            }
        }
    }

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = worker_with_breaker("http://cutoff-obs:8000", Duration::from_secs(60));
    worker.set_status(WorkerStatus::Ready);
    let worker_dyn: Arc<dyn Worker> = Arc::clone(&worker) as Arc<dyn Worker>;
    registry
        .register(Arc::clone(&worker_dyn))
        .expect("register worker");
    let rt = worker.runtime_state().expect("basic worker runtime");

    let standing = Arc::new(Counter::default());
    let _standing_guard =
        rt.register_readiness_observer(Arc::clone(&standing) as Arc<dyn WorkerReadinessObserver>);

    let rereg = Arc::new_cyclic(|weak| ReregisteringObserver {
        worker: Arc::clone(&worker),
        rt: Arc::clone(&rt),
        weak: weak.clone(),
        guard: Mutex::new(None),
        calls: AtomicUsize::new(0),
    });
    *rereg.guard.lock() = Some(
        rt.register_readiness_observer(Arc::clone(&rereg) as Arc<dyn WorkerReadinessObserver>),
    );

    assert!(worker.set_stall(Some(StallReason::Wedged)));
    assert_eq!(standing.0.load(Ordering::SeqCst), 2);
    assert_eq!(rereg.calls.load(Ordering::SeqCst), 1);

    assert!(worker.set_stall(Some(StallReason::Wedged)));
    assert_eq!(standing.0.load(Ordering::SeqCst), 3);
    assert_eq!(rereg.calls.load(Ordering::SeqCst), 2);

    drop(rereg.guard.lock().take());

    let late = Arc::new(Counter::default());
    let mut late_guard = None;
    let res = registry.with_current_worker(&worker_dyn, || {
        assert!(worker.set_stall(None));
        late_guard = Some(
            rt.register_readiness_observer(Arc::clone(&late) as Arc<dyn WorkerReadinessObserver>),
        );
        assert!(worker.set_stall(Some(StallReason::Wedged)));
    });
    assert!(res.is_some());
    assert_eq!(standing.0.load(Ordering::SeqCst), 5);
    assert_eq!(late.0.load(Ordering::SeqCst), 1);
    drop(late_guard);
}

#[test]
fn basic_worker_readiness_observer_returned_publish_lock_defers_until_unlock() {
    #[derive(Debug)]
    struct ReadOtherSpy {
        other: Arc<BasicWorker>,
        calls: AtomicUsize,
        observed: Mutex<Vec<bool>>,
    }

    impl WorkerReadinessObserver for ReadOtherSpy {
        fn on_readiness_changed(&self) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.observed
                .lock()
                .push(self.other.routing_state().eligible_ignoring_overload());
        }
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker_a = worker_with_breaker("http://ret-guard-a:8000", Duration::from_secs(60));
        let worker_b = worker_with_breaker("http://ret-guard-b:8000", Duration::from_secs(60));
        worker_a.set_status(WorkerStatus::Ready);
        worker_b.set_status(WorkerStatus::Ready);
        let rt_a = worker_a.runtime_state().expect("worker A runtime");
        let rt_b = worker_b.runtime_state().expect("worker B runtime");

        let spy_b = WorkerSpy::new(&worker_b);
        let _guard_b_obs = rt_b
            .register_readiness_observer(Arc::clone(&spy_b) as Arc<dyn WorkerReadinessObserver>);

        let returned_b = rt_a.with_publish_lock(|| {
            rt_b.with_publish_lock(|| rt_b.mark_published_stale());
            rt_b.publish_lock()
        });
        assert_eq!(spy_b.calls(), 0);
        drop(returned_b);
        assert_eq!(spy_b.calls(), 2);
        assert_eq!(spy_b.take_observed(), vec![true, true]);

        let spy_a = Arc::new(ReadOtherSpy {
            other: Arc::clone(&worker_b),
            calls: AtomicUsize::new(0),
            observed: Mutex::new(Vec::new()),
        });
        let _guard_a_obs = rt_a
            .register_readiness_observer(Arc::clone(&spy_a) as Arc<dyn WorkerReadinessObserver>);

        let raw_b = rt_b.publish_lock();
        rt_b.mark_published_stale();
        rt_a.with_publish_lock(|| rt_a.mark_published_stale());
        assert_eq!(spy_a.calls.load(Ordering::SeqCst), 0);
        drop(raw_b);
        assert_eq!(spy_a.calls.load(Ordering::SeqCst), 1);
        assert_eq!(std::mem::take(&mut *spy_a.observed.lock()), vec![true]);
        assert_eq!(spy_b.calls(), 4);
        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "returned publish_lock deadlocked deferred readiness observer"
    );
    handle
        .join()
        .expect("returned publish_lock test thread panicked");
}

#[test]
fn basic_worker_readiness_observer_raw_publish_lock_flushes_when_deferred_observer_panics() {
    #[derive(Debug)]
    struct PanickingObserver;

    impl WorkerReadinessObserver for PanickingObserver {
        fn on_readiness_changed(&self) {
            panic!("deferred B observer panic");
        }
    }

    let (tx, rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let worker_a = worker_with_breaker("http://raw-flush-a:8000", Duration::from_secs(60));
        let worker_b = worker_with_breaker("http://raw-flush-b:8000", Duration::from_secs(60));
        worker_a.set_status(WorkerStatus::Ready);
        worker_b.set_status(WorkerStatus::Ready);
        let rt_a = worker_a.runtime_state().expect("worker A runtime");
        let rt_b = worker_b.runtime_state().expect("worker B runtime");

        let spy_a = WorkerSpy::new(&worker_a);
        let _guard_a_obs = rt_a
            .register_readiness_observer(Arc::clone(&spy_a) as Arc<dyn WorkerReadinessObserver>);
        let _guard_b_obs = rt_b.register_readiness_observer(Arc::new(PanickingObserver));

        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard_a = rt_a.publish_lock();
            rt_b.with_publish_lock(|| rt_b.mark_published_stale());
            rt_a.mark_published_stale();
            assert_eq!(spy_a.calls(), 0);
            drop(guard_a);
        }))
        .expect_err("panicking B observer must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("deferred B observer panic")
        );
        assert_eq!(spy_a.calls(), 2);
        assert_eq!(spy_a.take_observed(), vec![true, true]);

        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard_a = rt_a.publish_lock();
            assert_eq!(rt_a.swap_published_state(CIRCUIT_OPEN_CODE), AVAILABLE_CODE);
            panic!("caller unwind under raw publish_lock");
        }))
        .expect_err("caller panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("caller unwind under raw publish_lock")
        );
        assert_eq!(spy_a.calls(), 4);
        assert_eq!(spy_a.take_observed(), vec![true, true]);

        let _ = tx.send(());
    });

    assert!(
        !matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "raw publish_lock unwind flush deadlocked readiness observer"
    );
    handle
        .join()
        .expect("raw publish_lock unwind flush test thread panicked");
}

#[test]
fn readiness_observer_recovers_after_wedged_clear_contends_with_below_threshold_breaker_failure() {
    use std::sync::atomic::AtomicBool;

    let worker = Arc::new(
        BasicWorkerBuilder::new("http://wedged-cb-contention-obs:8000")
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 10,
                ..CircuitBreakerConfig::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    assert!(worker.set_overloaded(true));
    assert!(worker.set_stall(Some(StallReason::Wedged)));
    let rt = worker.runtime_state().expect("basic worker runtime");

    #[derive(Debug)]
    struct ContendedSpy {
        worker: Arc<BasicWorker>,
        observed: Mutex<Vec<RoutingState>>,
        armed: AtomicBool,
        writer_start: Mutex<Option<mpsc::Sender<()>>>,
        writer_held: Mutex<Option<mpsc::Receiver<()>>>,
        read_done: Mutex<Option<mpsc::Sender<()>>>,
    }

    impl WorkerReadinessObserver for ContendedSpy {
        fn on_readiness_changed(&self) {
            let release = if self.armed.swap(false, Ordering::SeqCst) {
                if let Some(tx) = self.writer_start.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.writer_held.lock().take() {
                    rx.recv_timeout(Duration::from_secs(5))
                        .expect("below-threshold breaker writer held routing_seq");
                }
                self.read_done.lock().take()
            } else {
                None
            };
            let state = self.worker.routing_state();
            self.observed.lock().push(state);
            if let Some(tx) = release {
                let _ = tx.send(());
            }
        }
    }

    let (start_tx, start_rx) = mpsc::channel();
    let (held_tx, held_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let spy = Arc::new(ContendedSpy {
        worker: Arc::clone(&worker),
        observed: Mutex::new(Vec::new()),
        armed: AtomicBool::new(true),
        writer_start: Mutex::new(Some(start_tx)),
        writer_held: Mutex::new(Some(held_rx)),
        read_done: Mutex::new(Some(done_tx)),
    });
    let _guard =
        rt.register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);

    let w_bg = Arc::clone(&worker);
    let rt_bg = Arc::clone(&rt);
    let writer = thread::spawn(move || {
        start_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("observer signalled writer start");
        let write_guard = rt_bg.begin_routing_write();
        let _ = held_tx.send(());
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("observer completed contended routing_state read");
        w_bg.record_circuit_breaker_outcome(false);
        drop(write_guard);
    });

    assert!(worker.set_stall(None));
    writer
        .join()
        .expect("below-threshold breaker writer finished");
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);

    assert!(worker.set_overloaded(false));
    assert!(worker.published_available());

    let observed = spy.observed.lock().clone();
    assert!(
        !observed.is_empty() && !observed[0].can_execute,
        "contended dispatch read must stay conservative: {observed:?}"
    );
    assert!(
        observed
            .last()
            .copied()
            .is_some_and(RoutingState::eligible_ignoring_overload),
        "observer missed recovery after concurrent below-threshold breaker failure exited: {observed:?}"
    );

    spy.observed.lock().clear();
    assert!(worker.set_overloaded(true));
    let mut attempts = 0usize;
    let facts = worker.routing_state_slow_with(&rt, || {
        attempts += 1;
        worker.record_circuit_breaker_outcome(false);
    });
    assert_eq!(attempts, 4);
    assert!(!facts.can_execute);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    let retry_observed = spy.observed.lock().clone();
    assert!(
        retry_observed
            .last()
            .copied()
            .is_some_and(RoutingState::eligible_ignoring_overload),
        "observer must receive a corrective notification when retries exhaust with no active writer: {retry_observed:?}"
    );

    spy.observed.lock().clear();
    assert!(worker.set_stall(Some(StallReason::Wedged)));
    spy.observed.lock().clear();
    let held = rt.begin_routing_write();
    assert!(worker.set_stall(None));
    worker.record_circuit_breaker_outcome(false);
    drop(held);
    let publish_observed = spy.observed.lock().clone();
    assert!(
        publish_observed
            .last()
            .copied()
            .is_some_and(RoutingState::eligible_ignoring_overload),
        "observer must recover after publish_state_locked marks stale under contention: {publish_observed:?}"
    );
    assert_eq!(rt.published_state() & STALE_BIT, 0);
}
