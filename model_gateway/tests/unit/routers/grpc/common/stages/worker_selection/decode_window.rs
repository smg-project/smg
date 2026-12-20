use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType, WorkerType},
    pd::pairing::PdPairingMode,
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::types::PolicyConfig,
    routers::{
        common::{pd_admission, snapshot::test_support::counted},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "decode-window-model";

fn pin(runtime: RuntimeType, connection: ConnectionMode) -> WireConstraint {
    WireConstraint {
        runtime,
        connection,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    }
}

fn pd_stage(registry: Arc<WorkerRegistry>, mode: PdPairingMode) -> WorkerSelectionStage {
    let policies =
        Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(mode));
    WorkerSelectionStage::new(registry, policies, WorkerSelectionMode::PrefillDecode, None)
}

fn build_worker(
    url: &str,
    role: WorkerType,
    runtime: RuntimeType,
    connection: ConnectionMode,
    connector: Option<&str>,
    labels: &[(&str, &str)],
) -> BasicWorker {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(role)
        .runtime_type(runtime)
        .connection_mode(connection)
        .health_config(no_health_check());
    if let Some(connector) = connector {
        builder = builder.kv_connector(connector);
    }
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    builder.build()
}

fn stating(window: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: window,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn warm_grpc_pairs(registry: &WorkerRegistry, mode: PdPairingMode) {
    let _ = registry
        .get_canonical_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, mode);
}

#[test]
fn widest_decode_short_of_reads_no_worker_after_pair_index_is_built() {
    for total in [8usize, 64, 512] {
        let half = total / 2;
        let registry = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        for idx in 0..half {
            let prefill = build_worker(
                &format!("grpc://127.0.0.1:{}", 10_000 + idx),
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            );
            registry
                .register(counted(prefill, Arc::clone(&reads)))
                .expect("register prefill");
            let window = ((idx % 3) + 2).to_string();
            let decode = build_worker(
                &format!("grpc://127.0.0.1:{}", 20_000 + idx),
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[("max_running_requests", window.as_str())],
            );
            registry
                .register(counted(decode, Arc::clone(&reads)))
                .expect("register decode");
        }

        let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
        warm_grpc_pairs(&registry, PdPairingMode::Lenient);
        reads.store(0, Ordering::Relaxed);

        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 9),
            Some((9, 4)),
            "unpinned, {total} workers"
        );
        assert_eq!(
            stage.widest_decode_short_of(
                MODEL,
                Some(pin(RuntimeType::Vllm, ConnectionMode::Grpc)),
                |_| 9,
            ),
            Some((9, 4)),
            "pinned, {total} workers"
        );
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "widest_decode_short_of must read no worker on {total}-worker fleet"
        );
    }

    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    for idx in 0..256usize {
        let group = format!("group-{}", idx % 64);
        let prefill = build_worker(
            &format!("grpc://127.0.0.1:{}", 30_000 + idx),
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("pairing_protocol", group.as_str())],
        );
        registry
            .register(counted(prefill, Arc::clone(&reads)))
            .expect("register grouped prefill");
        let window = ((idx % 8) + 1).to_string();
        let decode = build_worker(
            &format!("grpc://127.0.0.1:{}", 40_000 + idx),
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[
                ("pairing_protocol", group.as_str()),
                ("max_running_requests", window.as_str()),
            ],
        );
        registry
            .register(counted(decode, Arc::clone(&reads)))
            .expect("register grouped decode");
    }

    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Strict);
    warm_grpc_pairs(&registry, PdPairingMode::Strict);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 8))
    );
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "64 distinct partner lists across 512 workers must read no worker"
    );
}

#[test]
fn widest_decode_short_of_handles_wire_constraints_mixed_partners_and_tie_breaking() {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in [
        build_worker(
            "grpc://127.0.0.1:11001",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11002",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[("max_running_requests", "4")],
        ),
        build_worker(
            "grpc://127.0.0.1:11003",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("MooncakeConnector"),
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11004",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("MooncakeConnector"),
            &[("max_running_requests", "8")],
        ),
        build_worker(
            "grpc://127.0.0.1:11005",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[
                ("pairing_protocol", "isolated"),
                ("max_running_requests", "32"),
            ],
        ),
    ] {
        registry.register(Arc::new(worker)).expect("register");
    }
    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Strict);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 10),
        Some((10, 8))
    );
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 8), None);

    let multi = Arc::new(WorkerRegistry::new());
    multi
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11101",
            WorkerType::Prefill,
            RuntimeType::TokenSpeed,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register");
    let ts_decode = multi
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11102",
            WorkerType::Decode,
            RuntimeType::TokenSpeed,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register");
    multi
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11103",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register");
    multi
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11104",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register");

    let stage = pd_stage(Arc::clone(&multi), PdPairingMode::Lenient);
    let rooms = |runtime| match runtime {
        RuntimeType::TokenSpeed => 10,
        RuntimeType::Vllm => 5,
        _ => 1,
    };
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, rooms),
        Some((5, 4))
    );
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |runtime| match runtime {
            RuntimeType::TokenSpeed => 6,
            RuntimeType::Vllm => 4,
            _ => 1,
        }),
        None
    );

    assert!(multi.replace(
        &ts_decode,
        Arc::new(build_worker(
            "grpc://127.0.0.1:11102",
            WorkerType::Decode,
            RuntimeType::TokenSpeed,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "8")],
        )),
    ));
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, rooms),
        Some((10, 8))
    );

    let pinned = Arc::new(WorkerRegistry::new());
    for worker in [
        build_worker(
            "grpc://127.0.0.1:11201",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11202",
            WorkerType::Decode,
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        ),
        build_worker(
            "grpc://127.0.0.1:11203",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11204",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
    ] {
        pinned.register(Arc::new(worker)).expect("register");
    }
    let stage = pd_stage(Arc::clone(&pinned), PdPairingMode::Lenient);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::Sglang, ConnectionMode::Grpc)),
            |_| 5,
        ),
        Some((5, 4))
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::Trtllm, ConnectionMode::Grpc)),
            |_| 5,
        ),
        None
    );

    let cross = Arc::new(WorkerRegistry::new());
    cross
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11301",
            WorkerType::Prefill,
            RuntimeType::TokenSpeed,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register");
    cross
        .register(Arc::new(build_worker(
            "tcp://127.0.0.1:11302",
            WorkerType::Decode,
            RuntimeType::TokenSpeed,
            ConnectionMode::Zmq,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register");
    let stage = pd_stage(Arc::clone(&cross), PdPairingMode::Lenient);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::TokenSpeed, ConnectionMode::Grpc)),
            |_| 5,
        ),
        None
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::TokenSpeed, ConnectionMode::Zmq)),
            |_| 5,
        ),
        None
    );

    cross
        .register(Arc::new(build_worker(
            "tcp://127.0.0.1:11303",
            WorkerType::Prefill,
            RuntimeType::TokenSpeed,
            ConnectionMode::Zmq,
            None,
            &[],
        )))
        .expect("register");
    cross
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11304",
            WorkerType::Decode,
            RuntimeType::TokenSpeed,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "8")],
        )))
        .expect("register");
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 8))
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::TokenSpeed, ConnectionMode::Grpc)),
            |_| 9,
        ),
        Some((9, 8))
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::TokenSpeed, ConnectionMode::Zmq)),
            |_| 9,
        ),
        Some((9, 4))
    );

    let shared_off = Arc::new(WorkerRegistry::new());
    for worker in [
        build_worker(
            "grpc://127.0.0.1:11401",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11402",
            WorkerType::Prefill,
            RuntimeType::Unspecified,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11403",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        ),
        build_worker(
            "grpc://127.0.0.1:11404",
            WorkerType::Decode,
            RuntimeType::Unspecified,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "8")],
        ),
    ] {
        shared_off.register(Arc::new(worker)).expect("register");
    }
    let stage = pd_stage(Arc::clone(&shared_off), PdPairingMode::Off);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 6), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 8))
    );

    let mismatched = Arc::new(WorkerRegistry::new());
    mismatched
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11501",
            WorkerType::Prefill,
            RuntimeType::Unspecified,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register");
    mismatched
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:11502",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register");
    let stage = pd_stage(mismatched, PdPairingMode::Lenient);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
}

#[test]
fn widest_decode_short_of_returns_none_when_empty_unbounded_disabled_or_other_router_can_serve() {
    let empty = Arc::new(WorkerRegistry::new());
    let stage = pd_stage(Arc::clone(&empty), PdPairingMode::Lenient);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);

    empty
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:12001",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register prefill");
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);

    empty
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:12002",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register bounded decode");
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );

    {
        let _disabled = pd_admission::disable_for_thread(true);
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    }
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );

    let http_decode = empty
        .register(Arc::new(build_worker(
            "http://127.0.0.1:12003",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Http,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register http decode");
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );

    let http_prefill = empty
        .register(Arc::new(build_worker(
            "http://127.0.0.1:12004",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Http,
            None,
            &[],
        )))
        .expect("register http prefill");
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    empty.remove(&http_prefill);
    empty.remove(&http_decode);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );

    for (url, mode) in [
        ("grpc://127.0.0.1:12005", ConnectionMode::Grpc),
        ("http://127.0.0.1:12006", ConnectionMode::Http),
    ] {
        let regular = empty
            .register(Arc::new(build_worker(
                url,
                WorkerType::Regular,
                RuntimeType::Vllm,
                mode,
                None,
                &[],
            )))
            .expect("register regular");
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
        empty.remove(&regular);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 5),
            Some((5, 4))
        );
    }

    let unbounded = empty
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:12007",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register unbounded decode");
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    empty.remove(&unbounded);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );
}

#[test]
fn widest_decode_short_of_tracks_generation_refreshes_and_reported_window_moves() {
    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    registry
        .register(counted(
            build_worker(
                "grpc://127.0.0.1:13001",
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                None,
                &[],
            ),
            Arc::clone(&reads),
        ))
        .expect("register prefill");
    let decode_id = registry
        .register(counted(
            build_worker(
                "grpc://127.0.0.1:13002",
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                None,
                &[("max_running_requests", "4")],
            ),
            Arc::clone(&reads),
        ))
        .expect("register decode");

    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
    warm_grpc_pairs(&registry, PdPairingMode::Lenient);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 4))
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    assert!(registry.replace(
        &decode_id,
        counted(
            build_worker(
                "grpc://127.0.0.1:13002",
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                None,
                &[("max_running_requests", "12")],
            ),
            Arc::clone(&reads),
        ),
    ));
    warm_grpc_pairs(&registry, PdPairingMode::Lenient);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 9), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 15),
        Some((15, 12))
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    assert!(registry.replace(
        &decode_id,
        counted(
            build_worker(
                "grpc://127.0.0.1:13002",
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                None,
                &[],
            ),
            Arc::clone(&reads),
        ),
    ));
    warm_grpc_pairs(&registry, PdPairingMode::Lenient);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 15), None);
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    let dynamic_registry = Arc::new(WorkerRegistry::new());
    dynamic_registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:13101",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        )))
        .expect("register prefill");
    let labelled = dynamic_registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:13102",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        )))
        .expect("register labelled decode");
    let reported: Arc<dyn Worker> = Arc::new(build_worker(
        "grpc://127.0.0.1:13103",
        WorkerType::Decode,
        RuntimeType::Vllm,
        ConnectionMode::Grpc,
        None,
        &[],
    ));
    dynamic_registry
        .register(Arc::clone(&reported))
        .expect("register reported decode");

    let stage = pd_stage(Arc::clone(&dynamic_registry), PdPairingMode::Lenient);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 6), None);

    reported.record_running_window(&stating(4));
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 6),
        Some((6, 4))
    );

    reported.record_running_window(&stating(12));
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 6), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 15),
        Some((15, 12))
    );

    reported.record_running_window(&stating(2));
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 6),
        Some((6, 4))
    );
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 4), None);

    dynamic_registry.remove(&labelled);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 6),
        Some((6, 2))
    );
}
