use std::{collections::HashMap, sync::Arc};

use crate::{identity::basic::Worker, test_support::BasicWorkerBuilder, worker::WorkerSpec};

fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect()
}

fn with_labels(pairs: &[(&str, &str)]) -> impl Worker {
    BasicWorkerBuilder::new("http://w:1")
        .labels(map(pairs))
        .build()
}

#[test]
fn a_window_label_wider_than_the_count_saturates_instead_of_reading_as_none() {
    for (value, expected) in [
        ("8", Some(8)),
        ("65535", Some(65535)),
        ("70000", Some(65535)),
        ("0", None),
        ("none", None),
    ] {
        let worker = with_labels(&[("max_running_requests", value)]);
        assert_eq!(worker.max_running_requests(), expected, "{value}");
    }
    let both = with_labels(&[("max_num_seqs", "16"), ("max_running_requests", "70000")]);
    assert_eq!(both.max_running_requests(), Some(16));
}

#[tracing_test::traced_test]
#[test]
fn a_window_label_that_names_no_window_gives_way_to_the_next_label() {
    for first in ["abc", "0"] {
        let worker = with_labels(&[("max_num_seqs", first), ("max_running_requests", "8")]);
        assert_eq!(worker.max_running_requests(), Some(8), "{first}");
    }
    logs_assert(|lines| {
        for first in ["abc", "0"] {
            let value = format!("value={first}");
            let logged = lines
                .iter()
                .filter(|line| line.contains("max_num_seqs") && line.contains(&value))
                .count();
            if logged != 1 {
                return Err(format!("{value} logged {logged} times"));
            }
        }
        Ok(())
    });
}

#[tracing_test::traced_test]
#[test]
fn a_skipped_window_label_is_logged_with_its_worker_a_bounded_preview_and_its_length() {
    let long = "x".repeat(4096);
    let shown = format!(
        "worker=http://w:1 label=max_num_seqs value={} bytes=4096",
        "x".repeat(32)
    );
    let short_shown = "worker=http://w:1 label=max_num_seqs value=abc bytes=3".to_string();
    for (value, logged) in [("abc", &short_shown), (long.as_str(), &shown)] {
        let worker = with_labels(&[("max_num_seqs", value)]);
        assert_eq!(worker.max_running_requests(), None);
        assert!(logs_contain(logged), "{logged}");
    }
    assert!(!logs_contain(&"x".repeat(33)));
}

#[test]
fn a_rebuilt_worker_reads_a_new_window_and_a_label_written_in_place_moves_none() {
    let mut worker = BasicWorkerBuilder::new("http://w:1")
        .label("max_num_seqs", "8")
        .build();
    Arc::make_mut(&mut worker.metadata.spec)
        .labels
        .insert("max_num_seqs".to_string(), "32".to_string());
    assert_eq!(worker.max_running_requests(), Some(8));

    let rebuilt = BasicWorkerBuilder::carrying(&(Arc::new(worker) as Arc<dyn Worker>)).build();
    assert_eq!(rebuilt.max_running_requests(), Some(32));
}

#[test]
fn grouped_discovered_dp_window_scales_once_and_respects_rank_override_and_attention_dp() {
    for (dp_size, expected) in [("1", 64), ("2", 128), ("4", 256), ("8", 512)] {
        let labels = map(&[("dp_size", dp_size), ("max_num_seqs", "64")]);
        let worker = BasicWorkerBuilder::new("grpc://vllm:30000")
            .labels(labels.clone())
            .discovered_labels(labels)
            .build();
        assert_eq!(
            worker.max_running_requests(),
            Some(expected),
            "grouped vLLM dp_size={dp_size}"
        );
    }

    let mut spec_dp = WorkerSpec::new("grpc://vllm-spec:30000");
    spec_dp.dp_size = Some(4);
    let discovered = map(&[("max_num_seqs", "64")]);
    let worker = BasicWorkerBuilder::from_spec(spec_dp)
        .labels(discovered.clone())
        .discovered_labels(discovered)
        .build();
    assert_eq!(worker.max_running_requests(), Some(256));

    let rank_labels = map(&[("dp_size", "4"), ("max_num_seqs", "64")]);
    for rank in 0..4 {
        let worker = BasicWorkerBuilder::new("grpc://vllm-rank:30000")
            .dp_config(rank, 4)
            .labels(rank_labels.clone())
            .discovered_labels(rank_labels.clone())
            .build();
        assert_eq!(
            worker.max_running_requests(),
            Some(64),
            "per-rank DP worker rank={rank} must not scale"
        );
    }

    let override_worker = BasicWorkerBuilder::new("grpc://vllm-override:30000")
        .labels(map(&[("dp_size", "4"), ("max_num_seqs", "80")]))
        .discovered_labels(map(&[("dp_size", "4"), ("max_num_seqs", "64")]))
        .build();
    assert_eq!(override_worker.max_running_requests(), Some(80));

    let sglang_attn = map(&[
        ("dp_size", "8"),
        ("enable_dp_attention", "true"),
        ("attn_dp_size", "8"),
        ("max_running_requests", "16384"),
    ]);
    let worker = BasicWorkerBuilder::new("grpc://sglang-attn:30000")
        .labels(sglang_attn.clone())
        .discovered_labels(sglang_attn)
        .build();
    assert_eq!(worker.max_running_requests(), Some(16384));

    let sglang_replicas = map(&[
        ("dp_size", "2"),
        ("attn_dp_size", "4"),
        ("max_running_requests", "4096"),
    ]);
    let worker = BasicWorkerBuilder::new("grpc://sglang-rep:30000")
        .labels(sglang_replicas.clone())
        .discovered_labels(sglang_replicas)
        .build();
    assert_eq!(worker.max_running_requests(), Some(8192));

    let tokenspeed_grpc = map(&[
        ("dp_size", "4"),
        ("enable_dp_attention", "true"),
        ("max_running_requests", "1024"),
    ]);
    let worker = BasicWorkerBuilder::new("grpc://ts-grpc:30000")
        .labels(tokenspeed_grpc.clone())
        .discovered_labels(tokenspeed_grpc)
        .build();
    assert_eq!(worker.max_running_requests(), Some(1024));

    let mut ts_zmq_spec = WorkerSpec::new("ipc:///tmp/ts-zmq");
    ts_zmq_spec.dp_size = Some(4);
    let ts_zmq = map(&[("attn_dp_size", "4"), ("max_num_seqs", "160")]);
    let worker = BasicWorkerBuilder::from_spec(ts_zmq_spec)
        .labels(ts_zmq.clone())
        .discovered_labels(ts_zmq)
        .build();
    assert_eq!(worker.max_running_requests(), Some(160));

    let fallback = map(&[
        ("dp_size", "2"),
        ("max_num_seqs", "0"),
        ("max_running_requests", "64"),
    ]);
    let worker = BasicWorkerBuilder::new("grpc://fallback:30000")
        .labels(fallback.clone())
        .discovered_labels(fallback)
        .build();
    assert_eq!(worker.max_running_requests(), Some(128));

    for bad_dp in ["0", "abc"] {
        let labels = map(&[("dp_size", bad_dp), ("max_num_seqs", "64")]);
        let worker = BasicWorkerBuilder::new("grpc://bad-dp:30000")
            .labels(labels.clone())
            .discovered_labels(labels)
            .build();
        assert_eq!(worker.max_running_requests(), Some(64), "{bad_dp}");
    }

    let max_u64 = u64::MAX.to_string();
    for (window, dp_size) in [
        ("32768", "4"),
        ("65535", max_u64.as_str()),
        (max_u64.as_str(), "8"),
    ] {
        let labels = map(&[("dp_size", dp_size), ("max_num_seqs", window)]);
        let worker = BasicWorkerBuilder::new("grpc://sat:30000")
            .labels(labels.clone())
            .discovered_labels(labels)
            .build();
        assert_eq!(
            worker.max_running_requests(),
            Some(u16::MAX),
            "window={window} dp_size={dp_size}"
        );
    }

    let initial = map(&[("dp_size", "2"), ("max_num_seqs", "64")]);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://rebuild:30000")
            .labels(initial.clone())
            .discovered_labels(initial)
            .build(),
    );
    assert_eq!(worker.max_running_requests(), Some(128));

    let refreshed = map(&[("dp_size", "2"), ("max_num_seqs", "128")]);
    let rebuilt: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&worker)
            .labels(refreshed.clone())
            .discovered_labels(refreshed)
            .build(),
    );
    assert_eq!(rebuilt.max_running_requests(), Some(256));

    let patched = BasicWorkerBuilder::carrying(&rebuilt)
        .labels(map(&[("dp_size", "2"), ("max_num_seqs", "80")]))
        .discovered_labels(map(&[("dp_size", "2")]))
        .build();
    assert_eq!(patched.max_running_requests(), Some(80));
}

#[test]
fn local_dp_size_scales_multi_frontend_window_while_keeping_cluster_dp_size() {
    use crate::identity::basic::{ConnectionMode, RuntimeType};

    for (local, expected) in [("1", 64), ("2", 128), ("4", 256)] {
        let spec_labels = map(&[("dp_size", "4"), ("max_num_seqs", "64")]);
        let discovered = map(&[
            ("dp_size", "4"),
            ("dp_size_local", local),
            ("max_num_seqs", "64"),
        ]);
        let worker = BasicWorkerBuilder::new("grpc://vllm-mf:30000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(spec_labels)
            .discovered_labels(discovered)
            .build();
        assert_eq!(
            worker.max_running_requests(),
            Some(expected),
            "dp_size=4 dp_size_local={local}"
        );
        assert_eq!(
            worker
                .metadata()
                .spec
                .labels
                .get("dp_size")
                .map(String::as_str),
            Some("4")
        );
    }

    let override_worker = BasicWorkerBuilder::new("grpc://vllm-mf-ov:30000")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .labels(map(&[("dp_size", "4"), ("max_num_seqs", "80")]))
        .discovered_labels(map(&[
            ("dp_size", "4"),
            ("dp_size_local", "2"),
            ("max_num_seqs", "64"),
        ]))
        .build();
    assert_eq!(override_worker.max_running_requests(), Some(80));

    for bad_local in ["0", "abc"] {
        let spec_labels = map(&[("dp_size", "4"), ("max_num_seqs", "64")]);
        let discovered = map(&[
            ("dp_size", "4"),
            ("dp_size_local", bad_local),
            ("max_num_seqs", "64"),
        ]);
        let vllm_worker = BasicWorkerBuilder::new("grpc://vllm-bad-local:30000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(spec_labels.clone())
            .discovered_labels(discovered.clone())
            .build();
        assert_eq!(vllm_worker.max_running_requests(), Some(64), "{bad_local}");

        let non_vllm = BasicWorkerBuilder::new("grpc://sglang-bad-local:30000")
            .labels(spec_labels)
            .discovered_labels(discovered)
            .build();
        assert_eq!(non_vllm.max_running_requests(), Some(256), "{bad_local}");
    }
}

#[test]
fn unverified_grouped_vllm_seeds_one_rank_and_refines_from_load_reports() {
    use crate::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    let build = |url: &str, discovered: &[(&str, &str)]| {
        let labels = map(&[("dp_size", "4"), ("max_num_seqs", "64")]);
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(labels)
            .discovered_labels(map(discovered))
            .build()
    };

    let unverified = build(
        "grpc://vllm-unverified:30000",
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    assert_eq!(unverified.metadata().running_window, None);
    assert!(unverified.running_window_moves().is_some());
    assert_eq!(unverified.max_running_requests(), Some(64));

    let partial = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            max_running_requests: 64,
            ..Default::default()
        }],
        ..Default::default()
    };
    unverified.record_running_window(&partial);
    assert_eq!(unverified.max_running_requests(), Some(64));

    let two_of_four = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: [2, 3]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 64,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    unverified.record_running_window(&two_of_four);
    assert_eq!(unverified.max_running_requests(), Some(128));

    let unverified_full = build(
        "grpc://vllm-unverified-full:30000",
        &[("dp_size", "4"), ("max_num_seqs", "64")],
    );
    assert_eq!(unverified_full.max_running_requests(), Some(64));
    let four_of_four = WorkerLoadResponse {
        dp_rank_count: 4,
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 64,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    unverified_full.record_running_window(&four_of_four);
    assert_eq!(unverified_full.max_running_requests(), Some(256));

    let verified_full = build(
        "grpc://vllm-verified-full:30000",
        &[
            ("dp_size", "4"),
            ("dp_size_local", "4"),
            ("max_num_seqs", "64"),
        ],
    );
    assert_eq!(verified_full.metadata().running_window, Some(256));
    assert_eq!(verified_full.max_running_requests(), Some(256));
}

#[test]
fn operator_dp_size_local_cannot_override_or_exceed_cluster_dp_size() {
    use crate::identity::basic::{ConnectionMode, RuntimeType};

    let huge = u64::MAX.to_string();
    for forged in ["8", huge.as_str()] {
        let verified_two = BasicWorkerBuilder::new("grpc://vllm-forge-1:30000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(map(&[
                ("dp_size", "4"),
                ("dp_size_local", forged),
                ("max_num_seqs", "64"),
            ]))
            .discovered_labels(map(&[
                ("dp_size", "4"),
                ("dp_size_local", "2"),
                ("max_num_seqs", "64"),
            ]))
            .build();
        assert_eq!(
            verified_two.max_running_requests(),
            Some(128),
            "forged={forged}"
        );

        let unverified = BasicWorkerBuilder::new("grpc://vllm-forge-2:30000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(map(&[
                ("dp_size", "4"),
                ("dp_size_local", forged),
                ("max_num_seqs", "64"),
            ]))
            .discovered_labels(map(&[("dp_size", "4"), ("max_num_seqs", "64")]))
            .build();
        assert_eq!(
            unverified.max_running_requests(),
            Some(64),
            "forged={forged}"
        );

        let non_vllm = BasicWorkerBuilder::new("grpc://sglang-forge:30000")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .labels(map(&[
                ("dp_size", "4"),
                ("dp_size_local", forged),
                ("max_num_seqs", "64"),
            ]))
            .discovered_labels(map(&[("dp_size", "4"), ("max_num_seqs", "64")]))
            .build();
        assert_eq!(
            non_vllm.max_running_requests(),
            Some(256),
            "forged={forged}"
        );
    }

    let out_of_range = BasicWorkerBuilder::new("grpc://vllm-oor:30000")
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .labels(map(&[("dp_size", "4"), ("max_num_seqs", "64")]))
        .discovered_labels(map(&[
            ("dp_size", "4"),
            ("dp_size_local", "8"),
            ("max_num_seqs", "64"),
        ]))
        .build();
    assert_eq!(out_of_range.max_running_requests(), Some(64));
}
