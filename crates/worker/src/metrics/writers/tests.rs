//! Run with `cargo test -p smg-worker --features runtime --lib metrics::writers::tests`.

use metrics_exporter_prometheus::PrometheusBuilder;

use super::{
    series::{WorkerSeries, WorkerSeriesRecorder},
    *,
};
use crate::{
    health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig},
    test_support::{assert_metric, gone, held, render_with_recorder, sorted_series},
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};

const CORE_LABELS: [&str; 4] = [
    "dp_rank=\"2\"",
    "model=\"m\"",
    "worker=\"http://w:1\"",
    "role=\"null\"",
];

#[test]
fn record_engine_load_sets_core_gauges_per_dp_rank() {
    let response = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 2,
            num_running_reqs: 7,
            num_waiting_reqs: 3,
            token_usage: 0.5,
            gen_throughput: 42.0,
            cache_hit_rate: 0.25,
            ..Default::default()
        }],
        ..Default::default()
    };

    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://w:1").0.as_ref(), "m", "null", &response);
    });

    // The exporter renders labels in insertion order, so assert on the
    // metric line's components rather than a fixed label ordering.
    assert_metric(&rendered, "smg_engine_running_requests", &CORE_LABELS, "7");
    assert_metric(&rendered, "smg_engine_waiting_requests", &CORE_LABELS, "3");
    assert_metric(&rendered, "smg_engine_gen_throughput", &CORE_LABELS, "42");
    assert!(
        !rendered.contains("smg_engine_pd_"),
        "PD gauges must not appear without a disagg section; rendered:\n{rendered}"
    );
}

#[test]
fn record_engine_load_sets_the_kv_capacity_when_the_engine_reports_it() {
    let mut response = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 2,
            token_usage: 0.5,
            max_total_num_tokens: 262_144,
            ..Default::default()
        }],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://w:1").0.as_ref(), "m", "null", &response);
    });
    assert_metric(
        &rendered,
        "smg_engine_kv_capacity_tokens",
        &CORE_LABELS,
        "262144",
    );
    assert_metric(&rendered, "smg_engine_token_usage", &CORE_LABELS, "0.5");

    response.loads[0].max_total_num_tokens = 0;
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://w:1").0.as_ref(), "m", "null", &response);
    });
    assert!(
        !rendered.contains("smg_engine_kv_capacity_tokens"),
        "a record without the capacity sets no series; rendered:\n{rendered}"
    );
    assert_metric(&rendered, "smg_engine_token_usage", &CORE_LABELS, "0.5");
}

#[test]
fn the_kv_block_size_of_a_model_is_a_gauge() {
    let rendered = render_with_recorder(|| {
        Metrics::set_kv_block_size("m", 16);
        Metrics::set_kv_block_size("m", 64);
    });
    assert_metric(
        &rendered,
        "smg_kv_block_size_tokens",
        &["model=\"m\""],
        "64",
    );
    let rendered = render_with_recorder(|| {
        Metrics::set_kv_block_size("m", 64);
        Metrics::set_kv_block_size("m", 0);
    });
    assert_metric(&rendered, "smg_kv_block_size_tokens", &["model=\"m\""], "0");
}

#[test]
fn record_engine_load_sets_pd_gauges_when_disagg_present() {
    let response = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            disagg_mode: Some("prefill".to_string()),
            kv_transfer_latency_ms: Some(3.5),
            kv_transfer_speed_gb_s: Some(12.0),
            prefill_queue_reqs: Some(9),
            decode_queue_reqs: Some(4),
            ..Default::default()
        }],
        ..Default::default()
    };

    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://w:1").0.as_ref(), "m", "null", &response);
    });

    let pd_labels = ["role=\"prefill\"", "worker=\"http://w:1\"", "dp_rank=\"0\""];
    assert_metric(
        &rendered,
        "smg_engine_pd_kv_transfer_latency_ms",
        &pd_labels,
        "3.5",
    );
    assert_metric(
        &rendered,
        "smg_engine_pd_prefill_queue_reqs",
        &pd_labels,
        "9",
    );
    assert_metric(
        &rendered,
        "smg_engine_pd_decode_queue_reqs",
        &pd_labels,
        "4",
    );
}

#[test]
fn record_engine_load_sums_running_and_waiting_per_rank_for_annotated_rollups() {
    let row = |worker: &str, dp_rank: i32, running: i32, waiting: i32| SchedulerLoadSnapshot {
        worker: Some(worker.to_string()),
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        ..Default::default()
    };
    let rollup = |loads: Vec<SchedulerLoadSnapshot>| WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 2,
        loads,
        ..Default::default()
    };
    let two_rows = rollup(vec![
        row("http://a:1", 0, 5, 2),
        row("http://b:1", 0, 7, 3),
        row("http://a:1", 1, 4, 1),
    ]);
    let reversed = rollup(vec![
        row("http://b:1", 0, 7, 3),
        row("http://a:1", 1, 4, 1),
        row("http://a:1", 0, 5, 2),
    ]);
    for keep in [false, true] {
        for response in [&two_rows, &reversed] {
            let rendered = render_with_recorder(|| {
                handles::force_on_this_thread(Some(keep));
                Metrics::record_engine_load(held("http://gw:1").0.as_ref(), "m", "null", response);
                handles::reset();
            });
            for expected in [
                "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 12",
                "smg_engine_waiting_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 5",
                "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 4",
                "smg_engine_waiting_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 1",
            ] {
                assert!(
                    rendered.lines().any(|line| line == expected),
                    "missing {expected} in:\n{rendered}"
                );
            }
        }
    }

    let shrunk = rollup(vec![row("http://a:1", 0, 5, 2)]);
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        let worker = held("http://gw:1").0;
        Metrics::record_engine_load(worker.as_ref(), "m", "null", &two_rows);
        Metrics::record_engine_load(worker.as_ref(), "m", "null", &shrunk);
        handles::reset();
    });
    for expected in [
        "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 5",
        "smg_engine_waiting_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 2",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
}

#[test]
fn record_engine_load_skips_verdict_excluded_ranks() {
    let single = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 9,
                max_total_num_tokens: 4096,
                verdict_excluded: true,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 2,
                max_total_num_tokens: 8192,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let excluded_rank = SchedulerLoadSnapshot {
        dp_rank: 2,
        num_running_reqs: 7,
        max_total_num_tokens: 4096,
        verdict_excluded: true,
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        let worker = held("http://w:1").0;
        Metrics::record_engine_load(worker.as_ref(), "m", "null", &single);
        Metrics::record_engine_rank_load(worker.as_ref(), "m", "null", &excluded_rank);
    });
    assert!(
        !rendered.contains("dp_rank=\"0\""),
        "verdict_excluded rank must not be exported:\n{rendered}"
    );
    assert!(
        !rendered.contains("dp_rank=\"2\""),
        "verdict_excluded rank load must not be exported:\n{rendered}"
    );
    assert!(
        rendered.lines().any(|line| {
            line == "smg_engine_running_requests{worker=\"http://w:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 2"
        }),
        "current rank missing:\n{rendered}"
    );

    let rollup = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 3,
        loads: vec![
            SchedulerLoadSnapshot {
                worker: Some("http://a:1".to_string()),
                dp_rank: 0,
                num_running_reqs: 3,
                max_total_num_tokens: 1000,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                worker: Some("http://b:1".to_string()),
                dp_rank: 0,
                num_running_reqs: 9,
                max_total_num_tokens: 3000,
                verdict_excluded: true,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                worker: Some("http://c:1".to_string()),
                dp_rank: 1,
                num_running_reqs: 5,
                verdict_excluded: true,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://gw:1").0.as_ref(), "m", "null", &rollup);
    });
    assert!(
        !rendered.contains("dp_rank=\"1\""),
        "verdict_excluded rollup rank must not be exported:\n{rendered}"
    );
    for expected in [
        "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 3",
        "smg_engine_kv_capacity_tokens{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 1000",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
}

#[test]
fn record_engine_load_aggregates_throughput_capacity_ratios_and_pd_queues_for_annotated_rollups() {
    let row = |worker: &str,
               dp_rank: i32,
               running: i32,
               waiting: i32,
               token_usage: f64,
               gen_throughput: f64,
               cache_hit_rate: f64,
               capacity: i32| SchedulerLoadSnapshot {
        worker: Some(worker.to_string()),
        dp_rank,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        token_usage,
        gen_throughput,
        cache_hit_rate,
        max_total_num_tokens: capacity,
        ..Default::default()
    };
    let with_pd = |mut snap: SchedulerLoadSnapshot,
                   mode: &str,
                   latency: Option<f64>,
                   speed: Option<f64>,
                   prefill_q: Option<i32>,
                   decode_q: Option<i32>| {
        snap.disagg_mode = Some(mode.to_string());
        snap.kv_transfer_latency_ms = latency;
        snap.kv_transfer_speed_gb_s = speed;
        snap.prefill_queue_reqs = prefill_q;
        snap.decode_queue_reqs = decode_q;
        snap
    };
    let a0 = with_pd(
        row("http://a:1", 0, 3, 1, 0.25, 40.0, 0.5, 1000),
        "prefill",
        Some(2.0),
        Some(10.0),
        Some(4),
        Some(1),
    );
    let b0 = with_pd(
        row("http://b:1", 0, 9, 40, 0.75, 60.0, 1.0, 3000),
        "prefill",
        Some(6.0),
        Some(20.0),
        Some(6),
        Some(3),
    );
    let a1 = with_pd(
        row("http://a:1", 1, 2, 8, 0.4, 25.0, 0.25, 2000),
        "decode",
        Some(1.5),
        Some(8.0),
        None,
        Some(5),
    );
    let full = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 3,
        loads: vec![a0.clone(), b0.clone(), a1.clone()],
        ..Default::default()
    };
    let reordered = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 3,
        loads: vec![b0, a1, a0],
        ..Default::default()
    };
    for keep in [false, true] {
        for response in [&full, &reordered] {
            let rendered = render_with_recorder(|| {
                handles::force_on_this_thread(Some(keep));
                Metrics::record_engine_load(held("http://gw:1").0.as_ref(), "m", "null", response);
                handles::reset();
            });
            for expected in [
                "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 12",
                "smg_engine_waiting_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 41",
                "smg_engine_token_usage{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.625",
                "smg_engine_gen_throughput{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 100",
                "smg_engine_cache_hit_rate{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.75",
                "smg_engine_kv_capacity_tokens{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 4000",
                "smg_engine_pd_kv_transfer_latency_ms{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 4",
                "smg_engine_pd_kv_transfer_speed_gb_s{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 15",
                "smg_engine_pd_prefill_queue_reqs{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 10",
                "smg_engine_pd_decode_queue_reqs{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 4",
                "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 2",
                "smg_engine_gen_throughput{worker=\"http://gw:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 25",
                "smg_engine_kv_capacity_tokens{worker=\"http://gw:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 2000",
                "smg_engine_pd_decode_queue_reqs{worker=\"http://gw:1\",role=\"decode\",dp_rank=\"1\"} 5",
            ] {
                assert!(
                    rendered.lines().any(|line| line == expected),
                    "keep={keep}: missing {expected} in:\n{rendered}"
                );
            }
        }
    }

    let partial = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 2,
        loads: vec![
            row("http://a:1", 0, 3, 1, 0.25, 40.0, 0.5, 1000),
            row("http://b:1", 0, 9, 40, 0.75, 60.0, 1.0, 0),
        ],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://gw:1").0.as_ref(), "m", "null", &partial);
    });
    for expected in [
        "smg_engine_token_usage{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.5",
        "smg_engine_gen_throughput{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 100",
        "smg_engine_cache_hit_rate{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.75",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    assert!(
        !rendered.contains("smg_engine_kv_capacity_tokens"),
        "partial capacity must not be exported:\n{rendered}"
    );

    let mixed_pd = |p2_q: i32, d1_q: i32| WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 3,
        loads: vec![
            with_pd(
                row("http://p1:1", 0, 1, 0, 0.5, 10.0, 0.5, 1000),
                "prefill",
                Some(2.0),
                None,
                Some(3),
                None,
            ),
            with_pd(
                row("http://p2:1", 0, 2, 0, 0.5, 15.0, 0.5, 1000),
                "prefill",
                None,
                None,
                Some(p2_q),
                None,
            ),
            with_pd(
                row("http://d1:1", 0, 4, 0, 0.5, 25.0, 0.5, 1000),
                "decode",
                None,
                None,
                None,
                Some(d1_q),
            ),
        ],
        ..Default::default()
    };
    for keep in [false, true] {
        let rendered = render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            let worker = held("http://gw:1").0;
            Metrics::record_engine_load(worker.as_ref(), "m", "null", &mixed_pd(4, 9));
            Metrics::record_engine_load(worker.as_ref(), "m", "null", &mixed_pd(8, 11));
            handles::reset();
        });
        for expected in [
            "smg_engine_pd_kv_transfer_latency_ms{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 2",
            "smg_engine_pd_prefill_queue_reqs{worker=\"http://gw:1\",role=\"prefill\",dp_rank=\"0\"} 11",
            "smg_engine_pd_decode_queue_reqs{worker=\"http://gw:1\",role=\"decode\",dp_rank=\"0\"} 11",
        ] {
            assert!(
                rendered.lines().any(|line| line == expected),
                "keep={keep}: missing {expected} in:\n{rendered}"
            );
        }
    }

    let mut excluded = row("http://b:1", 0, 9, 40, 0.75, 60.0, 1.0, 0);
    excluded.verdict_excluded = true;
    let with_excluded = WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 2,
        loads: vec![row("http://a:1", 0, 3, 1, 0.25, 40.0, 0.5, 1000), excluded],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://gw:1").0.as_ref(), "m", "null", &with_excluded);
    });
    for expected in [
        "smg_engine_running_requests{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 3",
        "smg_engine_token_usage{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.25",
        "smg_engine_gen_throughput{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 40",
        "smg_engine_kv_capacity_tokens{worker=\"http://gw:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 1000",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
}

#[test]
fn the_engine_load_set_renders_the_same_through_kept_handles() {
    let report = |running: i32, hit_rate: f64| WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: running,
                num_waiting_reqs: 1,
                token_usage: 0.5,
                gen_throughput: 42.0,
                cache_hit_rate: hit_rate,
                max_total_num_tokens: 262_144,
                disagg_mode: Some("prefill".to_string()),
                kv_transfer_latency_ms: Some(3.5),
                prefill_queue_reqs: Some(9),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: running + 1,
                cache_hit_rate: hit_rate,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let records = || {
        let (first, second) = (held("http://w:1").0, held("http://w:2").0);
        Metrics::record_engine_load(first.as_ref(), "m", "null", &report(7, 0.25));
        Metrics::record_engine_rank_load(first.as_ref(), "m", "null", &report(8, 0.75).loads[0]);
        Metrics::record_engine_load(second.as_ref(), "m2", "null", &report(1, 0.5));
    };
    let built = render_with_recorder(|| {
        handles::force_on_this_thread(Some(false));
        records();
        handles::reset();
    });
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    for expected in [
        "smg_engine_running_requests{worker=\"http://w:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 8",
        "smg_engine_running_requests{worker=\"http://w:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 8",
        "smg_engine_cache_hit_rate{worker=\"http://w:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 0.75",
        "smg_engine_cache_hit_rate{worker=\"http://w:1\",model=\"m\",dp_rank=\"1\",role=\"null\"} 0.25",
        "smg_engine_kv_capacity_tokens{worker=\"http://w:1\",model=\"m\",dp_rank=\"0\",role=\"null\"} 262144",
        "smg_engine_pd_kv_transfer_latency_ms{worker=\"http://w:1\",role=\"prefill\",dp_rank=\"0\"} 3.5",
        "smg_engine_pd_prefill_queue_reqs{worker=\"http://w:1\",role=\"prefill\",dp_rank=\"0\"} 9",
        "smg_engine_running_requests{worker=\"http://w:2\",model=\"m2\",dp_rank=\"1\",role=\"null\"} 2",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
    assert!(
        !kept.contains(
            "smg_engine_kv_capacity_tokens{worker=\"http://w:1\",model=\"m\",dp_rank=\"1\""
        ),
        "a rank whose loads carry no capacity has no capacity series:\n{kept}"
    );
    assert!(
        !kept.contains("smg_engine_pd_kv_transfer_speed_gb_s"),
        "a figure no load carried has no series:\n{kept}"
    );
}

#[test]
fn a_load_series_carries_its_workers_registered_role() {
    let load = |disagg_mode: Option<&str>| WorkerLoadResponse {
        timestamp: "t".to_string(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 5,
            max_total_num_tokens: 1_024,
            disagg_mode: disagg_mode.map(str::to_string),
            prefill_queue_reqs: disagg_mode.map(|_| 3),
            ..Default::default()
        }],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        Metrics::record_engine_load(held("http://d:1").0.as_ref(), "m", "decode", &load(None));
        Metrics::record_engine_load(
            held("http://p:1").0.as_ref(),
            "m",
            "prefill",
            &load(Some("prefill")),
        );
        Metrics::record_engine_load(held("http://r:1").0.as_ref(), "m", "null", &load(None));
    });
    for (worker, role) in [
        ("http://d:1", "decode"),
        ("http://p:1", "prefill"),
        ("http://r:1", "null"),
    ] {
        for (name, value) in [
            ("smg_engine_running_requests", "5"),
            ("smg_engine_kv_capacity_tokens", "1024"),
        ] {
            let expected = format!(
                "{name}{{worker=\"{worker}\",model=\"m\",dp_rank=\"0\",role=\"{role}\"}} {value}"
            );
            assert!(
                rendered.lines().any(|line| line == expected),
                "missing {expected} in:\n{rendered}"
            );
        }
    }
    assert_eq!(
        rendered
            .lines()
            .filter(|line| line.starts_with("smg_engine_running_requests{"))
            .count(),
        3,
        "one series a worker, under one role:\n{rendered}"
    );
    assert_eq!(
        rendered
            .lines()
            .filter(|line| line.starts_with("smg_engine_pd_prefill_queue_reqs{"))
            .collect::<Vec<_>>(),
        ["smg_engine_pd_prefill_queue_reqs{worker=\"http://p:1\",role=\"prefill\",dp_rank=\"0\"} 3"],
        "{rendered}"
    );
}

#[test]
fn the_registered_role_is_the_side_of_a_pair_or_null() {
    use crate::worker::WorkerType;
    assert_eq!(registered_engine_role(WorkerType::Prefill), "prefill");
    assert_eq!(registered_engine_role(WorkerType::Decode), "decode");
    assert_eq!(registered_engine_role(WorkerType::Regular), "null");
    assert_eq!(registered_engine_role(WorkerType::Encode), "null");
}

#[test]
fn test_intern_string_returns_same_arc() {
    let s1 = intern_string("test_model");
    let s2 = intern_string("test_model");

    assert!(Arc::ptr_eq(&s1, &s2));
    assert_eq!(&*s1, "test_model");
}

#[test]
fn test_intern_string_different_strings() {
    let s1 = intern_string("model_a");
    let s2 = intern_string("model_b");

    assert!(!Arc::ptr_eq(&s1, &s2));
    assert_eq!(&*s1, "model_a");
    assert_eq!(&*s2, "model_b");
}

#[test]
fn test_intern_string_empty() {
    let s1 = intern_string("");
    let s2 = intern_string("");

    assert!(Arc::ptr_eq(&s1, &s2));
    assert_eq!(&*s1, "");
}

#[test]
fn a_ranks_label_is_its_decimal_text_in_the_table_and_past_it() {
    for rank in [0, 1, 15, 16, 1000, -1] {
        assert_eq!(&*rank_label(rank), rank.to_string());
    }
}

#[test]
fn test_interner_size_grows() {
    let initial_size = interner_size();

    let unique = format!("unique_test_string_{initial_size}");
    intern_string(&unique);

    assert!(interner_size() > initial_size);
}

#[test]
fn kept_worker_counters_follow_the_workers_registrations() {
    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    let counts = || {
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        ["http://w1", "http://w2"].map(|worker| {
            rendered
                .lines()
                .find(|line| {
                    line.starts_with("smg_worker_requests_total{")
                        && line.contains(&format!("worker=\"{worker}\""))
                })
                .map(|line| line.rsplit(' ').next().unwrap_or_default().to_owned())
        })
    };
    let (w1, w2) = (held("http://w1").0, held("http://w2").0);
    handles::force_on_this_thread(Some(true));
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_worker_request(w1.as_ref());
        Metrics::record_worker_request(w1.as_ref());
        Metrics::record_worker_request(w2.as_ref());
        assert_eq!(counts(), [Some("2".to_owned()), Some("1".to_owned())]);

        workers.retire("http://w1", gone("http://w1"));
        handles::worker_set_changed();
        Metrics::record_worker_request(w1.as_ref());
        assert_eq!(counts(), [None, Some("1".to_owned())]);

        workers.activate("http://w1");
        handles::worker_set_changed();
        Metrics::record_worker_request(w1.as_ref());
        Metrics::record_worker_request(w1.as_ref());
        Metrics::record_worker_request(w2.as_ref());
        assert_eq!(counts(), [Some("2".to_owned()), Some("2".to_owned())]);
    });
    handles::reset();
}

#[test]
fn kept_worker_gauges_set_the_recorders_series() {
    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    workers.activate("http://w1");
    let value = |series: &str, worker: &str| -> Option<String> {
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        rendered
            .lines()
            .find(|line| {
                line.starts_with(&format!("{series}{{"))
                    && line.contains(&format!("worker=\"{worker}\""))
            })
            .map(|line| line.rsplit(' ').next().unwrap_or_default().to_owned())
    };
    let w1 = WorkerHandles::new("http://w1");
    handles::force_on_this_thread(Some(true));
    metrics::with_local_recorder(&recorder, || {
        Metrics::set_worker_requests_active(&w1, 3);
        Metrics::set_worker_requests_active(&w1, 2);
        Metrics::set_worker_cb_consecutive_failures(&w1, 1);
        Metrics::set_worker_cb_consecutive_successes(&w1, 4);
        Metrics::set_worker_routing_keys_active(&w1, 5);
        assert_eq!(
            value("smg_worker_requests_active", "http://w1").as_deref(),
            Some("2")
        );
        assert_eq!(
            value("smg_worker_cb_consecutive_failures", "http://w1").as_deref(),
            Some("1")
        );
        assert_eq!(
            value("smg_worker_cb_consecutive_successes", "http://w1").as_deref(),
            Some("4")
        );
        assert_eq!(
            value("smg_worker_routing_keys_active", "http://w1").as_deref(),
            Some("5")
        );

        workers.retire("http://w1", gone("http://w1"));
        handles::worker_set_changed();
        Metrics::set_worker_requests_active(&w1, 9);
        assert_eq!(value("smg_worker_requests_active", "http://w1"), None);

        workers.activate("http://w1");
        handles::worker_set_changed();
        Metrics::set_worker_requests_active(&w1, 1);
        assert_eq!(
            value("smg_worker_requests_active", "http://w1").as_deref(),
            Some("1")
        );
    });
    handles::reset();
}

#[test]
fn a_held_removed_worker_keeps_its_address_retired_through_upkeep() {
    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    let listed = || {
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        rendered.lines().any(|line| {
            line.starts_with("smg_worker_requests_total{") && line.contains("worker=\"http://w1\"")
        })
    };
    let w1 = held("http://w1").0;
    handles::force_on_this_thread(Some(true));
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_worker_request(w1.as_ref());
        assert!(listed());
        let (worker, witness) = held("http://w1");
        workers.retire("http://w1", witness);
        handles::worker_set_changed();
        workers.run_upkeep();
        Metrics::record_worker_request(w1.as_ref());
        assert!(!listed());
        assert_eq!(workers.retired_len(), 1);
        drop(worker);
        workers.run_upkeep();
        assert_eq!(workers.retired_len(), 0);
    });
    handles::reset();
}

#[test]
fn a_workers_handles_are_not_shared_with_another_worker_at_its_address() {
    let (first, second) = (held("http://w1").0, held("http://w1").0);
    handles::force_on_this_thread(Some(true));
    let under_first = render_with_recorder(|| Metrics::record_worker_request(first.as_ref()));
    let under_second = render_with_recorder(|| Metrics::record_worker_request(second.as_ref()));
    handles::reset();
    for rendered in [under_first, under_second] {
        assert!(
            rendered.contains("smg_worker_requests_total{"),
            "a record that went through another worker's handle: {rendered}"
        );
    }
}

#[test]
fn a_removal_or_the_registration_after_it_drops_the_kept_worker_counters() {
    let store = WorkerSeries::with_exporter_quantiles();
    assert!(!store.activate("http://first"), "a first registration");
    store.retire("http://w", gone("http://w"));
    assert!(store.activate("http://w"), "the end of a retirement");
    store.retire("http://w", gone("http://w"));
    store.run_upkeep();
    assert!(store.activate("http://first"), "the upkeep forgot one");
    assert!(!store.activate("http://first"), "the registration after it");

    // The witness is held so no other test's upkeep forgets the address before it registers again.
    series::installed_or_default();
    let (_removed, witness) = held("http://gone");
    let worker = WorkerHandles::new("http://w");
    let keeps = || {
        handles::Kept::current(&worker.kept)
            .requests
            .get()
            .is_some()
    };
    let _ = handles::Kept::current(&worker.kept)
        .requests
        .set(metrics::Counter::noop());
    Metrics::remove_worker_metrics("http://gone", witness);
    assert!(!keeps(), "a removal");
    let _ = handles::Kept::current(&worker.kept)
        .requests
        .set(metrics::Counter::noop());
    Metrics::worker_registered("http://gone");
    assert!(!keeps(), "the registration after it");
    // Another test's removal may move the generation at any moment, hence the tries.
    let kept = (0..100).any(|fresh| {
        let _ = handles::Kept::current(&worker.kept)
            .requests
            .set(metrics::Counter::noop());
        Metrics::worker_registered(&format!("http://fresh-{fresh}"));
        keeps()
    });
    assert!(kept, "a first registration");
}

#[test]
fn dropping_a_load_guard_after_removal_leaves_the_address_out_of_the_interner() {
    use crate::{
        identity::basic::WorkerLoadGuard,
        test_support::{ready_worker, WorkerRegistry},
    };

    let registry = WorkerRegistry::new();
    for keep in [true, false] {
        handles::force_on_this_thread(Some(keep));
        for key in [None, Some("sticky")] {
            let url = format!("http://removed-guard-{keep}-{}", key.is_some());
            let worker = ready_worker(&url, "m");
            let id = registry.register(Arc::clone(&worker)).expect("registered");
            let guard = WorkerLoadGuard::with_key(worker, key);
            assert!(is_interned(&url));

            registry.remove(&id).expect("removed");
            assert!(!is_interned(&url));
            drop(guard);
            assert!(!is_interned(&url), "key: {key:?}, handles kept: {keep}");
        }
    }
    handles::reset();
}

#[test]
fn worker_handle_writes_after_removal_leave_the_address_out_of_the_interner() {
    for keep in [true, false] {
        let url = format!("http://removed-handle-set-{keep}");
        let (worker, witness) = held(&url);
        let worker = worker.as_ref();
        let metrics = worker.metric_handles().expect("a worker with handles");
        let load = SchedulerLoadSnapshot::default();
        let writes: &[(&str, &dyn Fn())] = &[
            ("requests", &|| Metrics::record_worker_request(worker)),
            ("engine load", &|| {
                Metrics::record_engine_rank_load(worker, "m", "null", &load);
            }),
            ("active requests", &|| {
                Metrics::set_worker_requests_active(metrics, 1);
            }),
            ("routing keys", &|| {
                Metrics::set_worker_routing_keys_active(metrics, 1);
            }),
            ("success", &|| {
                Metrics::record_worker_cb_outcome(metrics, "success");
            }),
            ("failure", &|| {
                Metrics::record_worker_cb_outcome(metrics, "failure");
            }),
            ("failures", &|| {
                Metrics::set_worker_cb_consecutive_failures(metrics, 1);
            }),
            ("successes", &|| {
                Metrics::set_worker_cb_consecutive_successes(metrics, 1);
            }),
        ];
        handles::force_on_this_thread(Some(keep));
        for (_, write) in writes {
            write();
        }
        Metrics::remove_worker_metrics(&url, witness);
        for (name, write) in writes {
            write();
            assert!(!is_interned(&url), "{name}, handles kept: {keep}");
        }
    }
    handles::reset();
}

#[test]
fn kept_worker_outcome_counters_follow_the_workers_registrations() {
    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    workers.activate("http://w1");
    let value = |worker: &str, outcome: &str| -> Option<String> {
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_worker_cb_outcomes_total{")
                    && line.contains(&format!("worker=\"{worker}\""))
                    && line.contains(&format!("outcome=\"{outcome}\""))
            })
            .map(|line| line.rsplit(' ').next().unwrap_or_default().to_owned())
    };
    let w1 = WorkerHandles::new("http://w1");
    handles::force_on_this_thread(Some(true));
    metrics::with_local_recorder(&recorder, || {
        Metrics::record_worker_cb_outcome(&w1, "success");
        Metrics::record_worker_cb_outcome(&w1, "success");
        Metrics::record_worker_cb_outcome(&w1, "failure");
        assert_eq!(value("http://w1", "success").as_deref(), Some("2"));
        assert_eq!(value("http://w1", "failure").as_deref(), Some("1"));

        workers.retire("http://w1", gone("http://w1"));
        handles::worker_set_changed();
        Metrics::record_worker_cb_outcome(&w1, "success");
        assert_eq!(value("http://w1", "success"), None);

        workers.activate("http://w1");
        handles::worker_set_changed();
        Metrics::record_worker_cb_outcome(&w1, "success");
        assert_eq!(value("http://w1", "success").as_deref(), Some("1"));
    });
    handles::reset();
}

#[test]
fn a_breaker_record_renders_the_same_series_kept_and_built() {
    let record = |keep: bool| {
        render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            let breaker = CircuitBreaker::with_config_and_label(
                CircuitBreakerConfig::default(),
                "http://w1".to_string(),
            );
            for success in [true, true, false] {
                breaker.record_outcome(success);
            }
            assert!(breaker.record_outcome_while_closed(false));
            handles::reset();
        })
    };
    let kept = record(true);
    assert_eq!(sorted_series(&kept), sorted_series(&record(false)));
    for expected in [
        "smg_worker_cb_outcomes_total{worker=\"http://w1\",outcome=\"success\"} 2",
        "smg_worker_cb_outcomes_total{worker=\"http://w1\",outcome=\"failure\"} 2",
        "smg_worker_cb_consecutive_failures{worker=\"http://w1\"} 2",
        "smg_worker_cb_consecutive_successes{worker=\"http://w1\"} 0",
    ] {
        assert!(kept.contains(expected), "{expected} missing:\n{kept}");
    }
}

#[test]
fn the_kv_event_set_renders_the_same_through_kept_handles() {
    let records = || {
        for worker in ["grpc://w:1", "grpc://w:2"] {
            Metrics::record_kv_event_blocks(worker, "stored", 3);
            Metrics::record_kv_event_blocks(worker, "stored", 2);
            Metrics::record_kv_event_blocks(worker, "removed", 1);
            Metrics::record_kv_event_batch(worker, "applied");
            Metrics::record_kv_event_batch(worker, "applied");
            Metrics::record_kv_event_batch(worker, "load_only");
            Metrics::record_kv_event_apply(worker, 0.001);
            Metrics::record_kv_event_lag(worker, 0.25);
            Metrics::set_kv_index_blocks(worker, 9);
            Metrics::set_kv_index_blocks(worker, 4);
        }
    };
    let built = render_with_recorder(|| {
        handles::force_on_this_thread(Some(false));
        records();
        handles::reset();
    });
    let kept = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        records();
        handles::reset();
    });
    assert_eq!(sorted_series(&kept), sorted_series(&built));
    for expected in [
        "smg_kv_event_blocks_total{worker=\"grpc://w:1\",op=\"stored\"} 5",
        "smg_kv_event_blocks_total{worker=\"grpc://w:2\",op=\"removed\"} 1",
        "smg_kv_event_batches_total{worker=\"grpc://w:1\",disposition=\"applied\"} 2",
        "smg_kv_event_batches_total{worker=\"grpc://w:2\",disposition=\"load_only\"} 1",
        "smg_kv_event_apply_seconds_count{worker=\"grpc://w:2\"} 1",
        "smg_kv_event_lag_seconds_count{worker=\"grpc://w:1\"} 1",
        "smg_kv_index_blocks{worker=\"grpc://w:1\"} 4",
    ] {
        assert!(
            kept.lines().any(|line| line == expected),
            "missing {expected} in:\n{kept}"
        );
    }
}

#[test]
fn an_applied_batch_renders_as_its_separate_records() {
    let separate = || {
        Metrics::record_kv_event_blocks("grpc://w:1", "stored", 3);
        Metrics::record_kv_event_blocks("grpc://w:1", "removed", 1);
        Metrics::record_kv_event_lag("grpc://w:1", 0.25);
        Metrics::record_kv_event_batch("grpc://w:1", "applied");
        Metrics::record_kv_event_batch("grpc://w:2", "load_only");
    };
    let applied = || {
        Metrics::record_kv_event_applied("grpc://w:1", "stored", 3, 1, Some(0.25), "applied");
        Metrics::record_kv_event_applied("grpc://w:2", "stored", 0, 0, None, "load_only");
    };
    for keep in [false, true] {
        let render = |records: &dyn Fn()| {
            render_with_recorder(|| {
                handles::force_on_this_thread(Some(keep));
                records();
                handles::reset();
            })
        };
        let (got, want) = (render(&applied), render(&separate));
        assert_eq!(sorted_series(&got), sorted_series(&want), "keep {keep}");
        assert!(
            got.contains("smg_kv_event_lag_seconds_count{worker=\"grpc://w:1\"} 1"),
            "keep {keep}:\n{got}"
        );
    }
}

#[test]
fn clear_pd_admission_window_removes_from_series_and_resets_on_plain_recorder() {
    use crate::{
        identity::{
            basic::{ConnectionMode, WorkerType},
            builder::BasicWorkerBuilder,
        },
        model_card::ModelCard,
        test_support::no_health_check,
    };

    let grpc_decode = <BasicWorkerBuilder>::new("grpc://pd-clear:9001")
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .label("max_running_requests", "64")
        .health_config(no_health_check())
        .build();
    let http_decode = <BasicWorkerBuilder>::new("http://pd-clear:9002")
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Http)
        .label("max_running_requests", "16")
        .health_config(no_health_check())
        .build();

    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let series_recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    metrics::with_local_recorder(&series_recorder, || {
        gauge!(PD_ADMISSION_WINDOW, "worker" => grpc_decode.url().to_owned()).set(64.0);
        Metrics::clear_pd_admission_window_with(&grpc_decode, Some(&workers));
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        assert!(!rendered.contains(PD_ADMISSION_WINDOW), "{rendered}");
    });

    let plain_recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&plain_recorder, || {
        Metrics::set_pd_admission_window(&grpc_decode, Some(64));
        Metrics::clear_pd_admission_window_with(&grpc_decode, None);
        Metrics::clear_pd_admission_window_with(&http_decode, None);
    });
    let rendered = plain_recorder.handle().render();
    assert!(
        rendered.contains("smg_pd_admission_window{worker=\"grpc://pd-clear:9001\"} 0"),
        "{rendered}"
    );
    assert!(!rendered.contains("http://pd-clear:9002"), "{rendered}");
}

#[test]
fn plain_recorder_cleanup_skips_decoder_that_never_published_a_window() {
    use crate::{
        identity::{
            basic::{ConnectionMode, WorkerType},
            builder::BasicWorkerBuilder,
        },
        model_card::ModelCard,
        test_support::no_health_check,
    };

    let unpublished = <BasicWorkerBuilder>::new("grpc://pd-never-published:9003")
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .label("max_running_requests", "32")
        .health_config(no_health_check())
        .build();

    let plain_recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&plain_recorder, || {
        Metrics::clear_pd_admission_window_with(&unpublished, None);
    });
    let rendered = plain_recorder.handle().render();
    assert!(
        !rendered.contains("grpc://pd-never-published:9003"),
        "clearing an unpublished decoder must not mint a zero gauge:\n{rendered}"
    );
}

#[test]
fn rebuilt_decode_worker_removed_before_republication_resets_plain_recorder_gauge() {
    use crate::{
        identity::{
            basic::{ConnectionMode, WorkerType},
            builder::BasicWorkerBuilder,
        },
        model_card::ModelCard,
        registry::WorkerRegistry,
        test_support::{no_health_check, Members},
    };

    const URL: &str = "grpc://pd-rebuilt-remove:9004";
    let first: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .label("max_running_requests", "64")
            .health_config(no_health_check())
            .build(),
    );
    let rebuilt: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(URL)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .label("max_running_requests", "64")
            .health_config(no_health_check())
            .build(),
    );

    let plain_recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&plain_recorder, || {
        let registry = WorkerRegistry::<Members>::new();
        let id = registry.register(Arc::clone(&first)).expect("registers");
        Metrics::set_pd_admission_window(first.as_ref(), Some(64));
        assert!(registry.replace(&id, Arc::clone(&rebuilt)));
        Metrics::clear_pd_admission_window_with(rebuilt.as_ref(), None);
    });
    let rendered = plain_recorder.handle().render();
    assert!(
        rendered.contains(&format!("smg_pd_admission_window{{worker=\"{URL}\"}} 0")),
        "removing a rebuilt decoder before republication must reset plain-recorder gauge to 0:\n{rendered}"
    );
}

#[test]
fn kept_kv_event_handles_follow_the_workers_registrations() {
    let workers = Arc::new(WorkerSeries::with_exporter_quantiles());
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(&workers),
    );
    workers.activate("grpc://w1");
    let value = |name: &str| -> Option<String> {
        let mut rendered = String::new();
        workers.render_into(&mut rendered);
        rendered
            .lines()
            .find(|line| line.starts_with(&format!("{name}{{")))
            .map(|line| line.rsplit(' ').next().unwrap_or_default().to_owned())
    };
    let batch = |blocks: usize| {
        Metrics::record_kv_event_batch("grpc://w1", "applied");
        Metrics::set_kv_index_blocks("grpc://w1", blocks);
    };
    handles::force_on_this_thread(Some(true));
    metrics::with_local_recorder(&recorder, || {
        batch(3);
        batch(5);
        assert_eq!(value("smg_kv_event_batches_total").as_deref(), Some("2"));
        assert_eq!(value("smg_kv_index_blocks").as_deref(), Some("5"));

        workers.retire("grpc://w1", gone("grpc://w1"));
        handles::worker_set_changed();
        batch(7);
        assert_eq!(value("smg_kv_event_batches_total"), None);
        assert_eq!(value("smg_kv_index_blocks"), None);

        workers.activate("grpc://w1");
        handles::worker_set_changed();
        batch(2);
        assert_eq!(value("smg_kv_event_batches_total").as_deref(), Some("1"));
        assert_eq!(value("smg_kv_index_blocks").as_deref(), Some("2"));
    });
    handles::reset();
}

#[test]
fn set_engine_rank_gauges_keeps_pd_handles_per_role_up_to_cap() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use metrics::{
        Counter, Gauge, Histogram, Key, KeyName, Metadata, Recorder, SharedString, Unit,
    };

    use crate::worker::RankPdLoad;

    struct CountingGaugeRecorder<R> {
        inner: R,
        gauge_registrations: AtomicUsize,
    }

    impl<R: Recorder> Recorder for CountingGaugeRecorder<R> {
        fn describe_counter(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_counter(key, unit, description);
        }

        fn describe_gauge(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_gauge(key, unit, description);
        }

        fn describe_histogram(&self, key: KeyName, unit: Option<Unit>, description: SharedString) {
            self.inner.describe_histogram(key, unit, description);
        }

        fn register_counter(&self, key: &Key, metadata: &Metadata<'_>) -> Counter {
            self.inner.register_counter(key, metadata)
        }

        fn register_gauge(&self, key: &Key, metadata: &Metadata<'_>) -> Gauge {
            self.gauge_registrations.fetch_add(1, Ordering::Relaxed);
            self.inner.register_gauge(key, metadata)
        }

        fn register_histogram(&self, key: &Key, metadata: &Metadata<'_>) -> Histogram {
            self.inner.register_histogram(key, metadata)
        }
    }

    let prometheus = PrometheusBuilder::new().build_recorder();
    let handle = prometheus.handle();
    let recorder = CountingGaugeRecorder {
        inner: prometheus,
        gauge_registrations: AtomicUsize::new(0),
    };
    fn view_of<'a>(pd: &'a [RankPdLoad<'a>]) -> RankMetricsView<'a> {
        RankMetricsView {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            token_usage: 0.5,
            gen_throughput: 10.0,
            cache_hit_rate: 0.25,
            kv_capacity_tokens: Some(4096),
            pd,
        }
    }
    let labels = || handles::EngineLabels::new(Arc::from("http://pd-unit:1"), "m", 0);
    let mut rank = handles::EngineRankHandles::default();
    let kept_roles: Vec<String> = (0..handles::MAX_KEPT_PD_ROLES)
        .map(|i| format!("pd-role-unit-{i}"))
        .collect();
    let overflow_role = "pd-role-unit-overflow";

    metrics::with_local_recorder(&recorder, || {
        for (i, pd_role) in kept_roles.iter().enumerate() {
            let pd = [RankPdLoad {
                role: pd_role,
                kv_transfer_latency_ms: None,
                kv_transfer_speed_gb_s: None,
                prefill_queue_reqs: Some((i + 1) as i64),
                decode_queue_reqs: None,
            }];
            Metrics::set_engine_rank_gauges(Some(&mut rank), labels, "null", &view_of(&pd));
        }
        let after_warmup = recorder.gauge_registrations.load(Ordering::Relaxed);
        assert_eq!(after_warmup, 6 + handles::MAX_KEPT_PD_ROLES);

        let mixed = [
            RankPdLoad {
                role: &kept_roles[0],
                kv_transfer_latency_ms: None,
                kv_transfer_speed_gb_s: None,
                prefill_queue_reqs: Some(100),
                decode_queue_reqs: None,
            },
            RankPdLoad {
                role: &kept_roles[1],
                kv_transfer_latency_ms: None,
                kv_transfer_speed_gb_s: None,
                prefill_queue_reqs: Some(200),
                decode_queue_reqs: None,
            },
        ];
        Metrics::set_engine_rank_gauges(Some(&mut rank), labels, "null", &view_of(&mixed));
        assert_eq!(
            recorder.gauge_registrations.load(Ordering::Relaxed),
            after_warmup,
            "mixed roles within cap must not rebuild handles"
        );

        let overflow = [RankPdLoad {
            role: overflow_role,
            kv_transfer_latency_ms: None,
            kv_transfer_speed_gb_s: None,
            prefill_queue_reqs: Some(999),
            decode_queue_reqs: None,
        }];
        Metrics::set_engine_rank_gauges(Some(&mut rank), labels, "null", &view_of(&overflow));
        assert!(!is_interned(overflow_role));
        let after_overflow = recorder.gauge_registrations.load(Ordering::Relaxed);
        assert_eq!(after_overflow, after_warmup + 1);

        for (i, pd_role) in kept_roles.iter().enumerate() {
            let pd = [RankPdLoad {
                role: pd_role,
                kv_transfer_latency_ms: None,
                kv_transfer_speed_gb_s: None,
                prefill_queue_reqs: Some((i + 10) as i64),
                decode_queue_reqs: None,
            }];
            Metrics::set_engine_rank_gauges(Some(&mut rank), labels, "null", &view_of(&pd));
        }
        assert_eq!(
            recorder.gauge_registrations.load(Ordering::Relaxed),
            after_overflow,
            "overflow role must not evict kept PD handles"
        );
    });

    let rendered = handle.render();
    for (i, pd_role) in kept_roles.iter().enumerate() {
        let expected = format!(
            "smg_engine_pd_prefill_queue_reqs{{worker=\"http://pd-unit:1\",role=\"{pd_role}\",dp_rank=\"0\"}} {}",
            i + 10
        );
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing {expected} in:\n{rendered}"
        );
    }
    let expected_overflow = format!(
        "smg_engine_pd_prefill_queue_reqs{{worker=\"http://pd-unit:1\",role=\"{overflow_role}\",dp_rank=\"0\"}} 999"
    );
    assert!(
        rendered.lines().any(|line| line == expected_overflow),
        "missing {expected_overflow} in:\n{rendered}"
    );
}

#[test]
fn pd_role_label_reuses_known_roles_and_does_not_intern_unknown_ones() {
    for known in ["prefill", "decode", "encode", "null"] {
        let first = pd_role_label(known);
        let second = pd_role_label(known);
        assert!(
            Arc::ptr_eq(&first, &second),
            "{known} should reuse static Arc"
        );
        assert_eq!(&*first, known);
    }
    let unknown = "pd-role-label-unknown-test";
    let first = pd_role_label(unknown);
    let second = pd_role_label(unknown);
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(&*first, unknown);
    assert!(!is_interned(unknown));
}

#[test]
fn init_kv_event_series_describes_and_seeds_member_joined_at_zero() {
    let rendered = render_with_recorder(|| {
        describe_series();
        Metrics::init_kv_event_series("grpc://w:1");
    });

    assert!(
        rendered.lines().any(|line| {
            line.starts_with("# HELP smg_kv_event_resyncs_total ") && line.contains("member_joined")
        }),
        "HELP text must list member_joined; rendered:\n{rendered}"
    );
    for reason in [
        "out_of_range",
        "data_loss",
        "publisher_restart",
        "gap_cleared",
        "snapshot",
        "member_joined",
    ] {
        let reason_label = format!("reason=\"{reason}\"");
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_kv_event_resyncs_total{")
                    && line.contains("worker=\"grpc://w:1\"")
                    && line.contains(&reason_label)
                    && line.ends_with(" 0")
            }),
            "missing zero-seeded smg_kv_event_resyncs_total for {reason}; rendered:\n{rendered}"
        );
    }
}
