use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

use parking_lot::Mutex;

use super::*;
use crate::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    runtime::{
        PoolRoutingSummary, PublishedRouting, ReadinessObserverGuard, WorkerReadinessObserver,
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
