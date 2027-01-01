use std::{
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc, Barrier,
    },
    thread,
};

use metrics::{
    Counter, Gauge, GaugeFn, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
};
use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::{metrics::handles, test_support::render_with_recorder};

fn unkept_handles() -> impl Drop {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            handles::force_on_this_thread(None);
        }
    }
    handles::force_on_this_thread(Some(false));
    Guard
}

fn gauge_value(rendered: &str, name: &str, worker: &str) -> Option<u64> {
    let prefix = format!("{name}{{worker=\"{worker}\"}} ");
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(&prefix)?.parse::<u64>().ok())
}

fn outcome_value(rendered: &str, worker: &str, outcome: &str) -> Option<u64> {
    let prefix =
        format!("smg_worker_cb_outcomes_total{{worker=\"{worker}\",outcome=\"{outcome}\"}} ");
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(&prefix)?.parse::<u64>().ok())
}

#[test]
fn closed_outcome_failure_zeroes_success_streak_and_gauges() {
    let worker = "http://cb-closed-fail";
    let rendered = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 4,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker.to_string());
        for _ in 0..3 {
            cb.record_outcome(true);
        }
        assert_eq!(cb.consecutive_successes(), 3);
        assert!(cb.record_outcome_while_closed(false));

        let stats = cb.stats();
        assert_eq!(stats.state, CircuitState::Closed);
        assert_eq!(stats.consecutive_failures, 1);
        assert_eq!(stats.consecutive_successes, 0);
        assert_eq!(stats.total_successes, 3);
        assert_eq!(stats.total_failures, 1);
    });
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_failures", worker),
        Some(1)
    );
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_successes", worker),
        Some(0)
    );
    assert_eq!(outcome_value(&rendered, worker, "success"), Some(3));
    assert_eq!(outcome_value(&rendered, worker, "failure"), Some(1));
}

#[test]
fn closed_outcome_success_increments_success_streak_and_gauges() {
    let worker = "http://cb-closed-ok";
    let rendered = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 4,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker.to_string());
        assert!(cb.record_outcome_while_closed(false));
        assert!(cb.record_outcome_while_closed(false));
        assert_eq!(cb.consecutive_failures(), 2);

        for expected in 1..=3 {
            assert!(cb.record_outcome_while_closed(true));
            let stats = cb.stats();
            assert_eq!(stats.consecutive_failures, 0);
            assert_eq!(stats.consecutive_successes, expected);
        }
    });
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_failures", worker),
        Some(0)
    );
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_successes", worker),
        Some(3)
    );
    assert_eq!(outcome_value(&rendered, worker, "success"), Some(3));
    assert_eq!(outcome_value(&rendered, worker, "failure"), Some(2));
}

#[test]
fn closed_outcome_trip_and_rejected_non_closed_calls_publish_exact_metrics() {
    let worker = "http://cb-closed-trip";
    let rendered = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 2,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker.to_string());
        assert!(cb.record_outcome_while_closed(true));
        assert!(cb.record_outcome_while_closed(false));
        assert!(cb.record_outcome_while_closed(false));
        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (2, 0)
        );

        // Open and HalfOpen calls return false and emit no outcome counter or count update.
        assert!(!cb.record_outcome_while_closed(true));
        assert!(!cb.record_outcome_while_closed(false));
        assert!(cb.try_half_open());
        assert!(!cb.record_outcome_while_closed(true));
        assert!(!cb.record_outcome_while_closed(false));
        assert_eq!((cb.total_successes(), cb.total_failures()), (1, 2));
    });
    assert_eq!(outcome_value(&rendered, worker, "success"), Some(1));
    assert_eq!(outcome_value(&rendered, worker, "failure"), Some(2));
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_failures", worker),
        Some(0)
    );
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_successes", worker),
        Some(0)
    );
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_state", worker),
        Some(2)
    );
}

#[test]
fn direct_record_and_maintenance_methods_publish_expected_series() {
    let worker_direct = "http://cb-direct-only";
    let rendered_direct = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_direct.to_string());
        cb.record_success();
        cb.record_failure();
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (1, 0)
        );
    });
    assert_eq!(
        outcome_value(&rendered_direct, worker_direct, "success"),
        None
    );
    assert_eq!(
        outcome_value(&rendered_direct, worker_direct, "failure"),
        None
    );

    let worker_clear = "http://cb-clear-streak";
    let rendered_clear = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_clear.to_string());
        cb.record_outcome(false);
        cb.record_outcome(false);
        cb.clear_failure_streak();
        assert_eq!(cb.consecutive_failures(), 0);
    });
    assert_eq!(
        gauge_value(
            &rendered_clear,
            "smg_worker_cb_consecutive_failures",
            worker_clear
        ),
        Some(0)
    );

    let worker_readmit_closed = "http://cb-readmit-closed";
    let rendered_readmit_closed = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_readmit_closed.to_string());
        cb.record_outcome(false);
        assert!(!cb.readmit());
        assert_eq!(cb.consecutive_failures(), 0);
    });
    assert_eq!(
        gauge_value(
            &rendered_readmit_closed,
            "smg_worker_cb_consecutive_failures",
            worker_readmit_closed
        ),
        Some(0)
    );

    let worker_reset = "http://cb-reset-closed";
    let rendered_reset = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 3,
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_reset.to_string());
        cb.record_outcome(true);
        cb.record_outcome(true);
        cb.reset();
        assert_eq!(
            (cb.consecutive_failures(), cb.consecutive_successes()),
            (0, 0)
        );
    });
    assert_eq!(
        gauge_value(
            &rendered_reset,
            "smg_worker_cb_consecutive_failures",
            worker_reset
        ),
        Some(0)
    );
    assert_eq!(
        gauge_value(
            &rendered_reset,
            "smg_worker_cb_consecutive_successes",
            worker_reset
        ),
        Some(0)
    );
    assert_eq!(
        gauge_value(
            &rendered_reset,
            "smg_worker_cb_consecutive_successes",
            worker_reset
        ),
        Some(0)
    );

    let worker_readmit = "http://cb-readmit-open";
    let rendered_readmit = render_with_recorder(|| {
        let config = CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::from_secs(3600),
            ..Default::default()
        };
        let cb = CircuitBreaker::with_config_and_label(config, worker_readmit.to_string());
        cb.record_outcome(false);
        assert_eq!(cb.peek_state(), CircuitState::Open);
        assert!(cb.readmit());
        assert_eq!(cb.peek_state(), CircuitState::HalfOpen);
        assert!(!cb.readmit());
        assert_eq!(cb.peek_state(), CircuitState::HalfOpen);
    });
    assert_eq!(
        gauge_value(&rendered_readmit, "smg_worker_cb_state", worker_readmit),
        Some(2)
    );
    assert_eq!(
        gauge_value(
            &rendered_readmit,
            "smg_worker_cb_consecutive_failures",
            worker_readmit
        ),
        Some(0)
    );
}

#[test]
fn concurrent_outcomes_keep_final_gauges_and_totals_in_sync_with_circuit() {
    let worker = "http://cb-concurrent";
    let config = CircuitBreakerConfig {
        failure_threshold: 64,
        success_threshold: 2,
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };
    let cb = CircuitBreaker::with_config_and_label(config, worker.to_string());
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let barrier = Barrier::new(4);

    thread::scope(|scope| {
        for tid in 0..4usize {
            let (cb, barrier, recorder) = (&cb, &barrier, &recorder);
            scope.spawn(move || {
                metrics::with_local_recorder(recorder, || {
                    let _guard = unkept_handles();
                    barrier.wait();
                    for step in 0..250usize {
                        let ok = (step + tid) % 3 != 0;
                        if step % 2 == 0 {
                            cb.record_outcome(ok);
                        } else {
                            let _ = cb.record_outcome_while_closed(ok);
                        }
                        if step % 75 == 74 && tid == 0 {
                            cb.reset();
                        }
                    }
                });
            });
        }
    });

    let stats = cb.stats();
    assert!(
        stats.consecutive_failures == 0 || stats.consecutive_successes == 0,
        "both streaks nonzero: {stats:?}"
    );
    let rendered = handle.render();
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_failures", worker),
        Some(u64::from(stats.consecutive_failures))
    );
    assert_eq!(
        gauge_value(&rendered, "smg_worker_cb_consecutive_successes", worker),
        Some(u64::from(stats.consecutive_successes))
    );
    assert_eq!(
        outcome_value(&rendered, worker, "success"),
        Some(stats.total_successes)
    );
    assert_eq!(
        outcome_value(&rendered, worker, "failure"),
        Some(stats.total_failures)
    );
}

#[test]
fn transitions_publish_count_gauges_once_under_the_circuit_lock() {
    struct ProbeGauge {
        cb: Arc<CircuitBreaker>,
        writes: Arc<AtomicUsize>,
        locked_writes: Arc<AtomicUsize>,
    }
    impl GaugeFn for ProbeGauge {
        fn increment(&self, _: f64) {}
        fn decrement(&self, _: f64) {}
        fn set(&self, _: f64) {
            self.writes.fetch_add(1, AtomicOrdering::Relaxed);
            if self.cb.circuit.try_lock().is_none() {
                self.locked_writes.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
    }
    struct ProbeRecorder {
        cb: Arc<CircuitBreaker>,
        failure_writes: Arc<AtomicUsize>,
        failure_locked: Arc<AtomicUsize>,
    }
    impl Recorder for ProbeRecorder {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, _: &Key, _: &Metadata<'_>) -> Counter {
            Counter::noop()
        }
        fn register_gauge(&self, key: &Key, _: &Metadata<'_>) -> Gauge {
            if key.name() == "smg_worker_cb_consecutive_failures" {
                Gauge::from_arc(Arc::new(ProbeGauge {
                    cb: Arc::clone(&self.cb),
                    writes: Arc::clone(&self.failure_writes),
                    locked_writes: Arc::clone(&self.failure_locked),
                }))
            } else {
                Gauge::noop()
            }
        }
        fn register_histogram(&self, _: &Key, _: &Metadata<'_>) -> Histogram {
            Histogram::noop()
        }
    }

    let config = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };
    let cb = Arc::new(CircuitBreaker::with_config_and_label(
        config,
        "http://cb-single-publish".to_string(),
    ));
    let failure_writes = Arc::new(AtomicUsize::new(0));
    let failure_locked = Arc::new(AtomicUsize::new(0));
    let recorder = ProbeRecorder {
        cb: Arc::clone(&cb),
        failure_writes: Arc::clone(&failure_writes),
        failure_locked: Arc::clone(&failure_locked),
    };

    metrics::with_local_recorder(&recorder, || {
        let _guard = unkept_handles();
        let step_writes = |op: &dyn Fn()| -> usize {
            let before = failure_writes.load(AtomicOrdering::Relaxed);
            op();
            failure_writes.load(AtomicOrdering::Relaxed) - before
        };
        assert_eq!(step_writes(&|| cb.record_outcome(true)), 1);
        assert_eq!(step_writes(&|| cb.record_outcome(false)), 1);
        assert_eq!(step_writes(&|| cb.reset()), 1);
        assert_eq!(
            step_writes(&|| assert!(cb.record_outcome_while_closed(false))),
            1
        );
        assert_eq!(step_writes(&|| assert!(cb.try_half_open())), 1);
        assert_eq!(step_writes(&|| cb.record_outcome(true)), 1);
        assert_eq!(step_writes(&|| cb.clear_failure_streak()), 1);
    });
    assert_eq!(
        failure_locked.load(AtomicOrdering::Relaxed),
        failure_writes.load(AtomicOrdering::Relaxed),
        "every count gauge write must run under self.circuit"
    );
}

#[traced_test]
#[test]
fn open_success_warning_fires_only_when_circuit_is_open() {
    let config = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 2,
        timeout_duration: Duration::from_secs(3600),
        ..Default::default()
    };
    let cb = CircuitBreaker::with_config_and_label(config, "http://cb-warn".to_string());
    cb.record_outcome(true);
    assert!(!logs_contain("Success recorded while circuit is open"));

    cb.record_outcome(false);
    assert!(cb.try_half_open());
    cb.record_outcome(true);
    assert!(!logs_contain("Success recorded while circuit is open"));

    cb.record_outcome(false);
    assert_eq!(cb.peek_state(), CircuitState::Open);
    cb.record_outcome(true);
    assert!(logs_contain("Success recorded while circuit is open"));
}
