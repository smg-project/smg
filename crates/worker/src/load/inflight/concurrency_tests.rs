use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Barrier, Mutex,
    },
    thread,
};

use dashmap::DashMap;
use metrics::{
    Counter, Gauge, GaugeFn, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
};

use super::*;

#[derive(Default)]
struct RecordingGauge {
    values: Mutex<Vec<f64>>,
}

impl RecordingGauge {
    fn snapshot(&self) -> Vec<f64> {
        self.values.lock().unwrap().clone()
    }
}

impl GaugeFn for RecordingGauge {
    fn increment(&self, _value: f64) {}
    fn decrement(&self, _value: f64) {}
    fn set(&self, value: f64) {
        self.values.lock().unwrap().push(value);
    }
}

#[derive(Default)]
struct GaugeWriteRecorder {
    routing_keys_gauge: Arc<RecordingGauge>,
}

impl Recorder for GaugeWriteRecorder {
    fn describe_counter(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn describe_gauge(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn describe_histogram(&self, _key: KeyName, _unit: Option<Unit>, _description: SharedString) {}
    fn register_counter(&self, _key: &Key, _metadata: &Metadata<'_>) -> Counter {
        Counter::noop()
    }
    fn register_gauge(&self, key: &Key, _metadata: &Metadata<'_>) -> Gauge {
        if key.name() == "smg_worker_routing_keys_active" {
            Gauge::from_arc(Arc::clone(&self.routing_keys_gauge))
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
    let recorder = GaugeWriteRecorder::default();
    metrics::with_local_recorder(&recorder, || {
        let load = WorkerRoutingKeyLoad::new("http://gauge-skip-test:8000");

        // Missing-key decrements (both before and after map init) do not write the gauge.
        load.decrement("missing-uninit");
        assert_eq!(recorder.routing_keys_gauge.snapshot(), Vec::<f64>::new());

        // First request on "k1" (0 -> 1): writes 1.0 once.
        load.increment("k1");
        assert_eq!(recorder.routing_keys_gauge.snapshot(), vec![1.0]);

        load.decrement("missing-after-init");
        assert_eq!(recorder.routing_keys_gauge.snapshot(), vec![1.0]);

        // Warm sticky hits on "k1" (1 -> 2 -> 3 -> 2 -> 1): zero gauge writes.
        load.increment("k1");
        load.increment("k1");
        load.decrement("k1");
        load.decrement("k1");
        assert_eq!(load.value(), 1);
        assert_eq!(load.key_inflight("k1"), 1);
        assert_eq!(recorder.routing_keys_gauge.snapshot(), vec![1.0]);

        // Second distinct key "k2" (active_keys 1 -> 2): writes 2.0 once.
        load.increment("k2");
        load.increment("k2");
        load.decrement("k2");
        assert_eq!(recorder.routing_keys_gauge.snapshot(), vec![1.0, 2.0]);

        // Final decrements remove each key (2 -> 1 -> 0): write 1.0 and 0.0.
        load.decrement("k2");
        assert_eq!(recorder.routing_keys_gauge.snapshot(), vec![1.0, 2.0, 1.0]);
        load.decrement("k1");
        assert_eq!(
            recorder.routing_keys_gauge.snapshot(),
            vec![1.0, 2.0, 1.0, 0.0]
        );

        // Zombie-0 decrement does not write the gauge; zombie-0 increment heals and writes 1.0.
        let map = load.active_routing_keys.get().unwrap();
        map.insert("z1".to_string(), 0);
        load.decrement("z1");
        assert_eq!(
            recorder.routing_keys_gauge.snapshot(),
            vec![1.0, 2.0, 1.0, 0.0]
        );
        map.insert("z2".to_string(), 0);
        load.increment("z2");
        assert_eq!(
            recorder.routing_keys_gauge.snapshot(),
            vec![1.0, 2.0, 1.0, 0.0, 1.0]
        );
        load.decrement("z2");
        assert_eq!(
            recorder.routing_keys_gauge.snapshot(),
            vec![1.0, 2.0, 1.0, 0.0, 1.0, 0.0]
        );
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
    struct YieldingGauge {
        values: Mutex<Vec<f64>>,
    }
    impl GaugeFn for YieldingGauge {
        fn increment(&self, _value: f64) {}
        fn decrement(&self, _value: f64) {}
        fn set(&self, value: f64) {
            if value > 0.0 {
                for _ in 0..64 {
                    thread::yield_now();
                }
            }
            self.values.lock().unwrap().push(value);
        }
    }
    struct YieldingRecorder(Arc<YieldingGauge>);
    impl Recorder for YieldingRecorder {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> Counter {
            Counter::noop()
        }
        fn register_gauge(&self, key: &Key, _: &Metadata<'_>) -> Gauge {
            if key.name() == "smg_worker_routing_keys_active" {
                Gauge::from_arc(Arc::clone(&self.0))
            } else {
                Gauge::noop()
            }
        }
        fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> Histogram {
            Histogram::noop()
        }
    }

    const KEYS: [&str; 4] = ["g0", "g1", "g2", "g3"];
    let gauge = Arc::new(YieldingGauge {
        values: Mutex::new(Vec::new()),
    });
    let recorder = YieldingRecorder(Arc::clone(&gauge));
    let load = WorkerRoutingKeyLoad::new("http://gauge-convergence-race:8000");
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

    let writes = gauge.values.lock().unwrap();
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
    drop(writes);

    // Cross-thread increment/decrement handoff: thread A increments and yields inside `set(1.0)`
    // while thread B decrements to 0 and writes `0.0`. Without serialized `update_metrics()`,
    // thread A resumes and leaves the gauge stuck at stale `1.0`.
    for round in 0..64 {
        let key = format!("handoff-{round}");
        gauge.values.lock().unwrap().clear();
        let start = Barrier::new(2);
        thread::scope(|scope| {
            let load = &load;
            let recorder = &recorder;
            let start = &start;
            let key = key.as_str();
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    start.wait();
                    load.increment(key);
                });
            });
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    start.wait();
                    while load.key_inflight(key) == 0 {
                        std::hint::spin_loop();
                    }
                    load.decrement(key);
                });
            });
        });
        assert_eq!(load.value(), 0);
        assert_eq!(
            gauge.values.lock().unwrap().last().copied(),
            Some(0.0),
            "round {round}: final gauge must converge to 0.0, not stale 1.0"
        );
    }
}
