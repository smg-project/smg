use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc as sync_mpsc, Arc, Barrier,
    },
    thread,
    time::Duration,
};

use dashmap::DashMap;
use metrics::{
    Counter, Gauge, GaugeFn, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
};
use parking_lot::Mutex;

use super::*;

#[derive(Default)]
struct RecordingGauge {
    values: Mutex<Vec<f64>>,
}

impl RecordingGauge {
    fn snapshot(&self) -> Vec<f64> {
        self.values.lock().clone()
    }
}

impl GaugeFn for RecordingGauge {
    fn increment(&self, _value: f64) {}
    fn decrement(&self, _value: f64) {}
    fn set(&self, value: f64) {
        self.values.lock().push(value);
    }
}

struct OneGauge<G>(Arc<G>);

impl<G: Default> Default for OneGauge<G> {
    fn default() -> Self {
        Self(Arc::new(G::default()))
    }
}

impl<G: GaugeFn + Send + Sync + 'static> Recorder for OneGauge<G> {
    fn describe_counter(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn describe_gauge(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn describe_histogram(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn register_counter(&self, _key: &Key, _metadata: &Metadata<'_>) -> Counter {
        Counter::noop()
    }
    fn register_gauge(&self, key: &Key, _metadata: &Metadata<'_>) -> Gauge {
        if key.name() == "smg_worker_routing_keys_active" {
            Gauge::from_arc(Arc::clone(&self.0))
        } else {
            Gauge::noop()
        }
    }
    fn register_histogram(&self, _key: &Key, _metadata: &Metadata<'_>) -> Histogram {
        Histogram::noop()
    }
}

#[test]
fn decrement_clears_zombie_zero_entry_and_increment_heals_it_without_underflow() {
    let load = WorkerRoutingKeyLoad::new("http://zombie-test:8000");
    let map = load.active_routing_keys.get_or_init(DashMap::new);
    map.insert("zombie-dec".to_string(), 0);
    map.insert("zombie-inc".to_string(), 0);
    assert_eq!(load.value(), 0);
    assert_eq!(map.len(), 2);

    // Decrementing a zombie-0 entry removes it without underflowing active_keys.
    load.decrement("zombie-dec");
    assert_eq!(load.value(), 0);
    assert_eq!(load.key_inflight("zombie-dec"), 0);
    assert!(
        !map.contains_key("zombie-dec"),
        "zombie-0 entry must be removed on decrement"
    );

    // Incrementing a zombie-0 entry heals active_keys so its later decrement does not underflow.
    load.increment("zombie-inc");
    assert_eq!(load.value(), 1);
    assert_eq!(load.key_inflight("zombie-inc"), 1);

    load.decrement("zombie-inc");
    assert_eq!(load.value(), 0);
    assert_eq!(load.key_inflight("zombie-inc"), 0);
    assert_eq!(map.len(), 0);
}

#[test]
fn warm_key_increment_and_decrement_skip_unchanged_gauge_writes() {
    let recorder = OneGauge::<RecordingGauge>::default();
    metrics::with_local_recorder(&recorder, || {
        let load = WorkerRoutingKeyLoad::new("http://gauge-skip-test:8000");

        // Missing-key decrements (both before and after map init) do not write the gauge.
        load.decrement("missing-uninit");
        assert_eq!(recorder.0.snapshot(), Vec::<f64>::new());

        // First request on "k1" (0 -> 1): writes 1.0 once.
        load.increment("k1");
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        load.decrement("missing-after-init");
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        // Warm sticky hits on "k1" (1 -> 2 -> 3 -> 2 -> 1): zero gauge writes.
        load.increment("k1");
        load.increment("k1");
        load.decrement("k1");
        load.decrement("k1");
        assert_eq!(load.value(), 1);
        assert_eq!(load.key_inflight("k1"), 1);
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        // Second distinct key "k2" (active_keys 1 -> 2): writes 2.0 once.
        load.increment("k2");
        load.increment("k2");
        load.decrement("k2");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0]);

        // Final decrements remove each key (2 -> 1 -> 0): write 1.0 and 0.0.
        load.decrement("k2");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0, 1.0]);
        load.decrement("k1");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0, 1.0, 0.0]);

        // Zombie-0 decrement does not write the gauge; zombie-0 increment heals and writes 1.0.
        let map = load.active_routing_keys.get().unwrap();
        map.insert("z1".to_string(), 0);
        load.decrement("z1");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0, 1.0, 0.0]);
        map.insert("z2".to_string(), 0);
        load.increment("z2");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0, 1.0, 0.0, 1.0]);
        load.decrement("z2");
        assert_eq!(recorder.0.snapshot(), vec![1.0, 2.0, 1.0, 0.0, 1.0, 0.0]);
    });
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn concurrent_same_key_churn_never_overcounts_active_keys() {
    let load = WorkerRoutingKeyLoad::new("http://same-key-race:8000");
    let workers = 8;
    let readers = 2;
    let rounds = 15_000;
    let barrier = Barrier::new(workers + readers);
    let done = AtomicBool::new(false);
    let max_seen = AtomicUsize::new(0);

    thread::scope(|scope| {
        let _finish = SetOnDrop(&done);
        for _ in 0..readers {
            let load = &load;
            let barrier = &barrier;
            let done = &done;
            let max_seen = &max_seen;
            scope.spawn(move || {
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    let v = load.value();
                    max_seen.fetch_max(v, Ordering::Relaxed);
                    std::hint::spin_loop();
                }
            });
        }
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let load = &load;
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                for _ in 0..rounds {
                    load.increment("hot");
                    load.decrement("hot");
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    assert!(
        max_seen.load(Ordering::Relaxed) <= 1,
        "single routing key must never report active_keys > 1, observed {}",
        max_seen.load(Ordering::Relaxed)
    );
    assert_eq!(load.value(), 0);
    assert_eq!(load.key_inflight("hot"), 0);
    assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 0);
}

#[test]
fn concurrent_multi_key_churn_keeps_active_keys_bounded_and_clean() {
    const KEYS: [&str; 4] = ["k0", "k1", "k2", "k3"];
    let load = WorkerRoutingKeyLoad::new("http://multi-key-race:8000");
    let workers = 8;
    let readers = 2;
    let rounds = 6_000;
    let barrier = Barrier::new(workers + readers);
    let done = AtomicBool::new(false);
    let max_seen = AtomicUsize::new(0);

    thread::scope(|scope| {
        let _finish = SetOnDrop(&done);
        for _ in 0..readers {
            let load = &load;
            let barrier = &barrier;
            let done = &done;
            let max_seen = &max_seen;
            scope.spawn(move || {
                barrier.wait();
                while !done.load(Ordering::Acquire) {
                    max_seen.fetch_max(load.value(), Ordering::Relaxed);
                    std::hint::spin_loop();
                }
            });
        }
        let mut handles = Vec::with_capacity(workers);
        for tid in 0..workers {
            let load = &load;
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                for r in 0..rounds {
                    let key = KEYS[(r + tid) % KEYS.len()];
                    load.increment(key);
                    load.decrement(key);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    assert!(
        max_seen.load(Ordering::Relaxed) <= KEYS.len(),
        "active_keys exceeded key universe ({}), observed {}",
        KEYS.len(),
        max_seen.load(Ordering::Relaxed)
    );
    assert_eq!(load.value(), 0);
    assert_eq!(load.active_routing_keys.get().map_or(0, DashMap::len), 0);
}

#[test]
fn concurrent_churn_converges_routing_keys_gauge_to_zero() {
    struct HandoffGauge {
        load: Arc<WorkerRoutingKeyLoad>,
        values: Mutex<Vec<f64>>,
        signal_on_positive: Mutex<Option<sync_mpsc::Sender<()>>>,
    }

    impl GaugeFn for HandoffGauge {
        fn increment(&self, _value: f64) {}
        fn decrement(&self, _value: f64) {}
        fn set(&self, value: f64) {
            if value > 0.0 {
                if let Some(tx) = self.signal_on_positive.lock().take() {
                    let _ = tx.send(());
                    for _ in 0..1_000_000 {
                        if self.load.value() == 0 {
                            break;
                        }
                        thread::yield_now();
                    }
                    assert_eq!(
                        self.load.value(),
                        0,
                        "peer decrement did not clear active_keys during positive gauge write"
                    );
                    // Give an unserialized peer write time to overtake before recording `1.0`.
                    for _ in 0..16 {
                        thread::yield_now();
                    }
                }
            }
            self.values.lock().push(value);
        }
    }

    const KEYS: [&str; 4] = ["g0", "g1", "g2", "g3"];
    let load = Arc::new(WorkerRoutingKeyLoad::new(
        "http://gauge-convergence-race:8000",
    ));
    let gauge = Arc::new(HandoffGauge {
        load: Arc::clone(&load),
        values: Mutex::new(Vec::new()),
        signal_on_positive: Mutex::new(None),
    });
    let recorder = OneGauge(Arc::clone(&gauge));
    let workers = 8;
    let rounds = 400;
    let barrier = Barrier::new(workers);

    thread::scope(|scope| {
        for tid in 0..workers {
            let load = &load;
            let barrier = &barrier;
            let recorder = &recorder;
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    barrier.wait();
                    for r in 0..rounds {
                        let key = KEYS[(r + tid) % KEYS.len()];
                        load.increment(key);
                        load.decrement(key);
                    }
                });
            });
        }
    });

    {
        let writes = gauge.values.lock();
        assert!(
            !writes.is_empty(),
            "concurrent 0 <-> 1 churn must emit gauge writes"
        );
        assert_eq!(load.value(), 0);
        assert_eq!(
            writes.last().copied(),
            Some(0.0),
            "final gauge value must converge to 0.0 after concurrent churn"
        );
        assert!(
            writes.iter().all(|&v| v <= KEYS.len() as f64),
            "gauge value must stay within key universe"
        );
    }

    // Deterministic handoff: thread A signals inside `set(1.0)` and waits until thread B's
    // `decrement()` drops `active_keys` to 0. `metrics_lock` must keep writes ordered `[1.0, 0.0]`.
    for round in 0..16 {
        let key = format!("handoff-{round}");
        gauge.values.lock().clear();
        let (entered_tx, entered_rx) = sync_mpsc::channel();
        *gauge.signal_on_positive.lock() = Some(entered_tx);
        thread::scope(|scope| {
            let load = &load;
            let recorder = &recorder;
            let key = key.as_str();
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    load.increment(key);
                });
            });
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    entered_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("increment must enter positive gauge write");
                    load.decrement(key);
                });
            });
        });
        assert_eq!(load.value(), 0);
        assert_eq!(
            gauge.values.lock().as_slice(),
            &[1.0, 0.0],
            "round {round}: serialized handoff must write [1.0, 0.0] in order"
        );
    }
}

#[test]
fn retired_worker_guard_drop_does_not_overwrite_reregistered_workers_gauge() {
    use crate::{
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::WorkerType,
    };

    const URL: &str = "http://reregister-gauge-test:8000";
    let recorder = OneGauge::<RecordingGauge>::default();
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        let worker_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let id_a = registry
            .register(Arc::clone(&worker_a))
            .expect("register A");
        let guard_a = WorkerLoadGuard::with_key(Arc::clone(&worker_a), Some("key-a"));
        assert_eq!(recorder.0.snapshot().last().copied(), Some(1.0));

        // Remove A and register a fresh worker B at the same URL while A's guard is still held.
        assert!(registry.remove(&id_a).is_some());
        let worker_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        assert!(registry.register(Arc::clone(&worker_b)).is_some());
        recorder.0.values.lock().clear();

        let guard_b1 = WorkerLoadGuard::with_key(Arc::clone(&worker_b), Some("key-b"));
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        // Dropping retired A's in-flight guard must not overwrite B's active gauge with 0.0.
        drop(guard_a);
        assert_eq!(worker_a.routing_key_load(), 0);
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0],
            "retired worker guard drop must not overwrite re-registered worker gauge"
        );

        // Warm keyed traffic (1 -> 2 -> 1) on B keeps the gauge at 1.0, then final drop writes 0.0.
        let guard_b2 = WorkerLoadGuard::with_key(Arc::clone(&worker_b), Some("key-b"));
        drop(guard_b2);
        assert_eq!(worker_b.routing_key_load(), 1);
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        drop(guard_b1);
        assert_eq!(worker_b.routing_key_load(), 0);
        assert_eq!(recorder.0.snapshot(), vec![1.0, 0.0]);
    });
}

#[test]
fn retire_metrics_reset_plain_flag_controls_zero_write() {
    use crate::metrics::writers::is_interned;

    let recorder = OneGauge::<RecordingGauge>::default();
    metrics::with_local_recorder(&recorder, || {
        // Unpublished runtime: `retire_metrics(true)` emits no spurious 0.0 write.
        let idle_url = "http://unit-retire-idle:8000";
        let idle = WorkerRoutingKeyLoad::new(idle_url);
        idle.retire_metrics(true);
        assert_eq!(recorder.0.snapshot(), Vec::<f64>::new());
        assert!(!is_interned(idle_url));

        // Published runtime with `reset_plain = true`: resets to 0.0, and later decrements emit
        // no further writes.
        let active_url = "http://unit-retire-active:8000";
        let active = WorkerRoutingKeyLoad::new(active_url);
        active.increment("key-active");
        assert_eq!(recorder.0.snapshot(), vec![1.0]);
        active.retire_metrics(true);
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0, 0.0],
            "retire_metrics(true) must reset a published gauge to 0.0"
        );
        active.decrement("key-active");
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0, 0.0],
            "decrement after retire_metrics(true) must not write again"
        );

        // With `reset_plain = false` (series store installed), retiring does not emit a plain 0.0.
        recorder.0.values.lock().clear();
        let managed = WorkerRoutingKeyLoad::new("http://series-store-retire:8000");
        managed.increment("k");
        assert_eq!(recorder.0.snapshot(), vec![1.0]);
        managed.reactivate_metrics();
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0],
            "reactivate_metrics on a non-retired runtime must be a no-op"
        );
        managed.retire_metrics(false);
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0],
            "retire_metrics(false) must not write a plain-recorder 0.0"
        );
        managed.decrement("k");
        assert_eq!(recorder.0.snapshot(), vec![1.0]);
    });
}

#[test]
fn reregistering_removed_worker_handle_reactivates_and_republishes_gauge() {
    use crate::{
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::WorkerType,
    };

    let recorder = OneGauge::<RecordingGauge>::default();
    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();

        // Case (a): re-registering the removed handle while an active guard is still held
        // republishes its live count (1.0), warm traffic stays 1.0, and final drop writes 0.0.
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://same-handle-active:8000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let id1 = registry
            .register(Arc::clone(&worker))
            .expect("initial register");
        let guard1 = WorkerLoadGuard::with_key(Arc::clone(&worker), Some("k1"));
        assert_eq!(recorder.0.snapshot(), vec![1.0]);

        let removed = registry.remove(&id1).expect("remove worker");
        assert!(Arc::ptr_eq(&removed, &worker));
        recorder.0.values.lock().clear();

        let id2 = registry
            .register(Arc::clone(&removed))
            .expect("re-register active handle");
        assert_eq!(
            recorder.0.snapshot(),
            vec![1.0],
            "re-registering an active handle must republish its current count"
        );
        let guard2 = WorkerLoadGuard::with_key(Arc::clone(&removed), Some("k1"));
        drop(guard2);
        assert_eq!(recorder.0.snapshot(), vec![1.0]);
        drop(guard1);
        assert_eq!(recorder.0.snapshot(), vec![1.0, 0.0]);

        // Case (b): re-registering after draining to 0 emits no idle 0.0, and subsequent keyed
        // traffic publishes 1.0 then 0.0 normally.
        let removed2 = registry.remove(&id2).expect("remove drained worker");
        recorder.0.values.lock().clear();
        assert!(registry.register(Arc::clone(&removed2)).is_some());
        assert_eq!(
            recorder.0.snapshot(),
            Vec::<f64>::new(),
            "idle re-registration must not emit a spurious 0.0"
        );
        let guard3 = WorkerLoadGuard::with_key(Arc::clone(&removed2), Some("k2"));
        assert_eq!(recorder.0.snapshot(), vec![1.0]);
        drop(guard3);
        assert_eq!(recorder.0.snapshot(), vec![1.0, 0.0]);
    });
}

#[test]
fn reregistering_removed_worker_handle_republishes_under_worker_series_recorder() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::{
        metrics::series::{self, WorkerSeriesRecorder},
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::WorkerType,
    };

    let store = Arc::clone(series::installed_or_default());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&store),
    );
    let url = "http://same-handle-series-rereg:8000";
    let rendered_value = || -> Option<String> {
        let mut rendered = String::new();
        store.render_into(&mut rendered);
        let needle = format!("worker=\"{url}\"");
        rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_worker_routing_keys_active{") && line.contains(&needle)
            })
            .and_then(|line| line.rsplit(' ').next().map(str::to_owned))
    };

    metrics::with_local_recorder(&recorder, || {
        let registry = WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .build(),
        );
        let id1 = registry
            .register(Arc::clone(&worker))
            .expect("initial register");
        let guard1 = WorkerLoadGuard::with_key(Arc::clone(&worker), Some("k1"));
        assert_eq!(rendered_value().as_deref(), Some("1"));

        let removed = registry.remove(&id1).expect("remove worker");
        assert!(Arc::ptr_eq(&removed, &worker));
        assert_eq!(
            rendered_value(),
            None,
            "removed worker series must be retired from WorkerSeries"
        );

        let id2 = registry
            .register(Arc::clone(&removed))
            .expect("re-register active handle");
        assert_eq!(
            rendered_value().as_deref(),
            Some("1"),
            "Metrics::worker_registered must unretire the URL before reactivate_routing_key_metrics republishes"
        );

        let guard2 = WorkerLoadGuard::with_key(Arc::clone(&removed), Some("k1"));
        drop(guard2);
        assert_eq!(rendered_value().as_deref(), Some("1"));

        drop(guard1);
        assert_eq!(rendered_value().as_deref(), Some("0"));
        let _ = registry.remove(&id2);
    });
}
