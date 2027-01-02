use std::{
    any::Any,
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use async_trait::async_trait;
use openai_protocol::{
    model_card::ModelCard,
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus},
};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerMetadata, WorkerType},
        error::WorkerResult,
        running_window::{ReportedWindow, WindowSource},
    },
    pd::pairing::PdPairingMode,
    test_support::no_health_check,
};
use tokio::sync::watch;

use super::*;
use crate::routers::{
    common::{
        pd_admission,
        placement::tests::{engine_registry, stock_engine_on},
        snapshot::test_support::counted,
    },
    grpc::backend_client::BasicWorkerBuilder,
};

const MODEL: &str = "decode-window-model";

#[derive(Debug)]
struct DynamicCountedWorker {
    inner: BasicWorker,
    reads: Arc<AtomicUsize>,
    window_reads: Arc<AtomicUsize>,
}

impl DynamicCountedWorker {
    fn wrap(
        inner: BasicWorker,
        reads: Arc<AtomicUsize>,
        window_reads: Arc<AtomicUsize>,
    ) -> Arc<dyn Worker> {
        Arc::new(Self {
            inner,
            reads,
            window_reads,
        })
    }
}

#[async_trait]
impl Worker for DynamicCountedWorker {
    fn metadata(&self) -> &WorkerMetadata {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        &self.metadata().spec.worker_type
    }
    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata().spec.connection_mode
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
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn max_running_requests(&self) -> Option<u16> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.window_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.max_running_requests()
    }
    fn record_running_window(&self, load: &WorkerLoadResponse) {
        self.inner.record_running_window(load);
    }
    fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
        self.window_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.running_window_moves()
    }
    fn reported_window(&self) -> Option<WindowSource<'_>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.window_reads.fetch_add(1, Ordering::Relaxed);
        self.inner.reported_window()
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
}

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
    let policies = engine_registry().with_pd_pairing_mode(mode);
    stock_engine_on(&policies, "round_robin");
    let mode = WorkerSelectionMode::PrefillDecode;
    WorkerSelectionStage::new(registry, Arc::new(policies), mode, None)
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

#[test]
fn widest_decode_short_of_reads_no_worker_without_warming_pair_index() {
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
            "widest_decode_short_of must read no worker on cold {total}-worker fleet"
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
fn pd_pairs_init_does_not_read_decode_running_windows() {
    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    let window_reads = Arc::new(AtomicUsize::new(0));
    for idx in 0..16usize {
        let group = format!("group-{}", idx % 4);
        let prefill = build_worker(
            &format!("grpc://127.0.0.1:{}", 50_000 + idx),
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("pairing_protocol", group.as_str())],
        );
        registry
            .register(DynamicCountedWorker::wrap(
                prefill,
                Arc::clone(&reads),
                Arc::clone(&window_reads),
            ))
            .expect("register prefill");
        let decode = build_worker(
            &format!("grpc://127.0.0.1:{}", 51_000 + idx),
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[
                ("pairing_protocol", group.as_str()),
                ("max_running_requests", "4"),
            ],
        );
        registry
            .register(DynamicCountedWorker::wrap(
                decode,
                Arc::clone(&reads),
                Arc::clone(&window_reads),
            ))
            .expect("register decode");
    }

    window_reads.store(0, Ordering::Relaxed);
    let _ = registry
        .get_canonical_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, PdPairingMode::Lenient);
    assert_eq!(
        window_reads.load(Ordering::Relaxed),
        0,
        "pd_pairs initialization must not read decode running windows"
    );
}

#[test]
fn widest_decode_short_of_reads_no_unlabelled_worker_after_reported_window_moves() {
    for total in [8usize, 512] {
        let half = total / 2;
        let registry = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        let window_reads = Arc::new(AtomicUsize::new(0));
        let mut decodes = Vec::with_capacity(half);
        for idx in 0..half {
            let prefill = build_worker(
                &format!("grpc://127.0.0.1:{}", 52_000 + idx),
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            );
            registry
                .register(DynamicCountedWorker::wrap(
                    prefill,
                    Arc::clone(&reads),
                    Arc::clone(&window_reads),
                ))
                .expect("register prefill");
            let decode = DynamicCountedWorker::wrap(
                build_worker(
                    &format!("grpc://127.0.0.1:{}", 53_000 + idx),
                    WorkerType::Decode,
                    RuntimeType::Vllm,
                    ConnectionMode::Grpc,
                    Some("NixlConnector"),
                    &[],
                ),
                Arc::clone(&reads),
                Arc::clone(&window_reads),
            );
            registry
                .register(Arc::clone(&decode))
                .expect("register decode");
            decodes.push(decode);
        }

        let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
        reads.store(0, Ordering::Relaxed);
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "unreported unlabelled fleet ({total} workers) must read no worker"
        );

        for decode in &decodes {
            decode.record_running_window(&stating(4));
        }
        reads.store(0, Ordering::Relaxed);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 5),
            Some((5, 4)),
            "unlabelled fleet ({total} workers) reporting 4"
        );
        assert_eq!(
            stage.widest_decode_short_of(
                MODEL,
                Some(pin(RuntimeType::Vllm, ConnectionMode::Grpc)),
                |_| 5,
            ),
            Some((5, 4)),
            "pinned unlabelled fleet ({total} workers)"
        );
        assert_eq!(
            reads.load(Ordering::Relaxed),
            0,
            "reported unlabelled fleet ({total} workers) must read no worker"
        );

        decodes[0].record_running_window(&stating(12));
        reads.store(0, Ordering::Relaxed);
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 13),
            Some((13, 12))
        );
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        decodes[0].record_running_window(&stating(2));
        reads.store(0, Ordering::Relaxed);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 5),
            Some((5, 4))
        );
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        registry
            .register(Arc::new(build_worker(
                &format!("grpc://127.0.0.1:{}", 53_900 + total),
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[("max_running_requests", "8")],
            )))
            .expect("register fixed wide decode");
        decodes[0].record_running_window(&stating(12));
        reads.store(0, Ordering::Relaxed);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 13),
            Some((13, 12))
        );
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 9), None);
        assert_eq!(reads.load(Ordering::Relaxed), 0);

        decodes[0].record_running_window(&stating(4));
        reads.store(0, Ordering::Relaxed);
        assert_eq!(
            stage.widest_decode_short_of(MODEL, None, |_| 9),
            Some((9, 8))
        );
        assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
        assert_eq!(reads.load(Ordering::Relaxed), 0);
    }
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
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 6),
        Some((6, 4))
    );
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 4))
    );

    let supported_off = Arc::new(WorkerRegistry::new());
    for worker in [
        build_worker(
            "grpc://127.0.0.1:11411",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11412",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11413",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        ),
        build_worker(
            "grpc://127.0.0.1:11414",
            WorkerType::Decode,
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "8")],
        ),
        build_worker(
            "grpc://127.0.0.1:11415",
            WorkerType::Prefill,
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11416",
            WorkerType::Decode,
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "32")],
        ),
    ] {
        supported_off.register(Arc::new(worker)).expect("register");
    }
    let stage = pd_stage(supported_off, PdPairingMode::Off);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 6), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 8))
    );
    assert_eq!(
        stage.widest_decode_short_of(
            MODEL,
            Some(pin(RuntimeType::Trtllm, ConnectionMode::Grpc)),
            |_| 64,
        ),
        Some((64, 32))
    );

    let trtllm_only = Arc::new(WorkerRegistry::new());
    for worker in [
        build_worker(
            "grpc://127.0.0.1:11421",
            WorkerType::Prefill,
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ),
        build_worker(
            "grpc://127.0.0.1:11422",
            WorkerType::Decode,
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "1")],
        ),
    ] {
        trtllm_only.register(Arc::new(worker)).expect("register");
    }
    let stage = pd_stage(trtllm_only, PdPairingMode::Lenient);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 2),
        Some((2, 1))
    );
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 1), None);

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

    let http_reads = Arc::new(AtomicUsize::new(0));
    let http_decode = empty
        .register(counted(
            build_worker(
                "http://127.0.0.1:12003",
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Http,
                None,
                &[("max_running_requests", "4")],
            ),
            Arc::clone(&http_reads),
        ))
        .expect("register http decode");
    http_reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );
    assert_eq!(http_reads.load(Ordering::Relaxed), 0);

    let http_prefill_mismatch = empty
        .register(counted(
            build_worker(
                "http://127.0.0.1:12009",
                WorkerType::Prefill,
                RuntimeType::Sglang,
                ConnectionMode::Http,
                None,
                &[],
            ),
            Arc::clone(&http_reads),
        ))
        .expect("register incompatible http prefill");
    http_reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );
    assert_eq!(
        http_reads.load(Ordering::Relaxed),
        0,
        "cold mixed-fleet lookup must not scan incompatible HTTP PD workers"
    );
    empty.remove(&http_prefill_mismatch);

    let http_prefill = empty
        .register(counted(
            build_worker(
                "http://127.0.0.1:12004",
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Http,
                None,
                &[],
            ),
            Arc::clone(&http_reads),
        ))
        .expect("register http prefill");
    http_reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(
        http_reads.load(Ordering::Relaxed),
        0,
        "cold mixed-fleet lookup must not scan compatible HTTP PD workers"
    );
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

#[derive(Debug)]
struct WatchOnlyCountedWorker {
    inner: BasicWorker,
    reads: Arc<AtomicUsize>,
}

#[async_trait]
impl Worker for WatchOnlyCountedWorker {
    fn metadata(&self) -> &WorkerMetadata {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        &self.metadata().spec.worker_type
    }
    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata().spec.connection_mode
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
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn max_running_requests(&self) -> Option<u16> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.max_running_requests()
    }
    fn record_running_window(&self, load: &WorkerLoadResponse) {
        self.inner.record_running_window(load);
    }
    fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
        self.inner.running_window_moves()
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
}

#[test]
fn widest_decode_short_of_reads_no_worker_for_watch_only_decodes() {
    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    let mut decodes = Vec::new();
    for idx in 0..8usize {
        let prefill: Arc<dyn Worker> = Arc::new(WatchOnlyCountedWorker {
            inner: build_worker(
                &format!("grpc://127.0.0.1:{}", 54_000 + idx),
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            ),
            reads: Arc::clone(&reads),
        });
        registry.register(prefill).expect("register prefill");
        let decode: Arc<dyn Worker> = Arc::new(WatchOnlyCountedWorker {
            inner: build_worker(
                &format!("grpc://127.0.0.1:{}", 55_000 + idx),
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            ),
            reads: Arc::clone(&reads),
        });
        registry
            .register(Arc::clone(&decode))
            .expect("register decode");
        decodes.push(decode);
    }

    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
    for decode in &decodes {
        decode.record_running_window(&stating(4));
    }
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "watch-only decodes must not be scanned on the request path"
    );

    decodes[0].record_running_window(&stating(12));
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:55999",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[("max_running_requests", "8")],
        )))
        .expect("register fixed wide decode");
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        None,
        "watch-only decode must keep bucket unbounded against 9 rooms beside fixed 8-slot decode"
    );
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "fixed wide decode must not scan watch-only decodes on the request path"
    );
}

#[derive(Debug)]
struct CustomReportedWorker {
    inner: BasicWorker,
    window: ReportedWindow,
    reads: Arc<AtomicUsize>,
}

#[async_trait]
impl Worker for CustomReportedWorker {
    fn metadata(&self) -> &WorkerMetadata {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        &self.metadata().spec.worker_type
    }
    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata().spec.connection_mode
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
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn reported_window(&self) -> Option<WindowSource<'_>> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        Some(self.window.source())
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
}

#[test]
fn widest_decode_short_of_reads_no_worker_for_custom_reported_window_source() {
    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    let mut decodes = Vec::new();
    for idx in 0..8usize {
        let prefill = Arc::new(CustomReportedWorker {
            inner: build_worker(
                &format!("grpc://127.0.0.1:{}", 56_000 + idx),
                WorkerType::Prefill,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            ),
            window: ReportedWindow::default(),
            reads: Arc::clone(&reads),
        });
        registry.register(prefill).expect("register prefill");
        let decode = Arc::new(CustomReportedWorker {
            inner: build_worker(
                &format!("grpc://127.0.0.1:{}", 57_000 + idx),
                WorkerType::Decode,
                RuntimeType::Vllm,
                ConnectionMode::Grpc,
                Some("NixlConnector"),
                &[],
            ),
            window: ReportedWindow::default(),
            reads: Arc::clone(&reads),
        });
        registry
            .register(Arc::clone(&decode) as Arc<dyn Worker>)
            .expect("register decode");
        decodes.push(decode);
    }

    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    for decode in &decodes {
        decode.record_running_window(&stating(4));
        assert_eq!(pd_admission::admission_window(decode.as_ref()), Some(4));
    }
    reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 5),
        Some((5, 4))
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    decodes[0].window.set(12);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 13),
        Some((13, 12))
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:57999",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[("max_running_requests", "8")],
        )))
        .expect("register fixed wide decode");
    decodes[0].window.set(4);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 9),
        Some((9, 8))
    );
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 5), None);
    assert_eq!(reads.load(Ordering::Relaxed), 0);
}

#[test]
fn widest_decode_short_of_suppresses_permanent_refusal_on_multi_runtime_window_race() {
    use std::sync::atomic::AtomicBool;

    for (first_rt, second_rt) in [
        (RuntimeType::Vllm, RuntimeType::TokenSpeed),
        (RuntimeType::TokenSpeed, RuntimeType::Vllm),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        registry
            .register(Arc::new(build_worker(
                "grpc://127.0.0.1:58001",
                WorkerType::Prefill,
                first_rt,
                ConnectionMode::Grpc,
                None,
                &[],
            )))
            .expect("register first prefill");
        let narrow = Arc::new(CustomReportedWorker {
            inner: build_worker(
                "grpc://127.0.0.1:58002",
                WorkerType::Decode,
                first_rt,
                ConnectionMode::Grpc,
                None,
                &[],
            ),
            window: ReportedWindow::default(),
            reads: Arc::clone(&reads),
        });
        registry
            .register(Arc::clone(&narrow) as Arc<dyn Worker>)
            .expect("register narrow decode first");
        registry
            .register(Arc::new(build_worker(
                "grpc://127.0.0.1:58003",
                WorkerType::Prefill,
                second_rt,
                ConnectionMode::Grpc,
                None,
                &[],
            )))
            .expect("register second prefill");
        let wide = Arc::new(CustomReportedWorker {
            inner: build_worker(
                "grpc://127.0.0.1:58004",
                WorkerType::Decode,
                second_rt,
                ConnectionMode::Grpc,
                None,
                &[],
            ),
            window: ReportedWindow::default(),
            reads: Arc::clone(&reads),
        });
        registry
            .register(Arc::clone(&wide) as Arc<dyn Worker>)
            .expect("register wide decode second");

        let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
        narrow.window.set(4);
        wide.window.set(8);
        let moved = AtomicBool::new(false);
        let result = stage.widest_decode_short_of(MODEL, None, |rt| {
            if rt == first_rt && !moved.swap(true, Ordering::SeqCst) {
                narrow.window.set(8);
                wide.window.set(4);
            }
            5
        });
        assert_eq!(
            result, None,
            "widen-then-shrink across runtimes starting at {first_rt:?} must not return permanent 400"
        );
        assert!(
            moved.load(Ordering::SeqCst),
            "no race was injected at {first_rt:?}"
        );
    }
}

#[test]
fn widest_decode_short_of_ignores_inflight_unsupported_runtime_move_when_supported_exists() {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    for trtllm_first in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let trt_only = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        let vllm_prefill: Arc<dyn Worker> = Arc::new(build_worker(
            "grpc://127.0.0.1:58101",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ));
        let vllm_decode: Arc<dyn Worker> = Arc::new(build_worker(
            "grpc://127.0.0.1:58102",
            WorkerType::Decode,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            None,
            &[("max_running_requests", "4")],
        ));
        let trt_prefill: Arc<dyn Worker> = Arc::new(build_worker(
            "grpc://127.0.0.1:58103",
            WorkerType::Prefill,
            RuntimeType::Trtllm,
            ConnectionMode::Grpc,
            None,
            &[],
        ));
        let trt_decode = Arc::new(CustomReportedWorker {
            inner: build_worker(
                "grpc://127.0.0.1:58104",
                WorkerType::Decode,
                RuntimeType::Trtllm,
                ConnectionMode::Grpc,
                None,
                &[],
            ),
            window: ReportedWindow::default(),
            reads: Arc::clone(&reads),
        });
        trt_decode.window.set(4);

        let rx = trt_decode.window.moves();
        let held = rx.borrow();
        let trt_bg = Arc::clone(&trt_decode);
        let writer = thread::spawn(move || {
            trt_bg.window.set(8);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while trt_decode.window.get() != Some(8) && Instant::now() < deadline {
            thread::yield_now();
        }
        let observed = trt_decode.window.get();

        let workers = if trtllm_first {
            [
                Arc::clone(&trt_prefill),
                Arc::clone(&trt_decode) as Arc<dyn Worker>,
                vllm_prefill,
                vllm_decode,
            ]
        } else {
            [
                vllm_prefill,
                vllm_decode,
                Arc::clone(&trt_prefill),
                Arc::clone(&trt_decode) as Arc<dyn Worker>,
            ]
        };
        for worker in workers {
            registry.register(worker).expect("register mixed worker");
        }
        trt_only
            .register(trt_prefill)
            .expect("register trtllm prefill");
        trt_only
            .register(Arc::clone(&trt_decode) as Arc<dyn Worker>)
            .expect("register trtllm decode");

        let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
        let trt_only_stage = pd_stage(Arc::clone(&trt_only), PdPairingMode::Lenient);
        let mixed_result = stage.widest_decode_short_of(MODEL, None, |_| 5);
        let inflight_only = trt_only_stage.widest_decode_short_of(MODEL, None, |_| 9);

        drop(held);
        writer.join().expect("trtllm window writer thread");

        assert_eq!(observed, Some(8));
        assert_eq!(
            mixed_result,
            Some((5, 4)),
            "in-flight unsupported TRT-LLM move must not suppress vLLM 400 (trtllm_first={trtllm_first})"
        );
        assert_eq!(
            inflight_only, None,
            "unsupported-only fleet must still suppress 400 while its own move is in flight"
        );
        assert_eq!(
            trt_only_stage.widest_decode_short_of(MODEL, None, |_| 9),
            Some((9, 8)),
            "unsupported-only fleet must refuse once the in-flight move settles at 8"
        );
        trt_decode.window.set(4);
        assert_eq!(
            trt_only_stage.widest_decode_short_of(MODEL, None, |_| 5),
            Some((5, 4)),
            "unsupported-only fleet must still refuse once settled"
        );
    }
}

#[test]
fn widest_decode_short_of_uses_scaled_grouped_dp_decode_window() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:58201",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[],
        )))
        .expect("register prefill");
    let grouped_decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:58202")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector("NixlConnector")
            .label("dp_size", "4")
            .label("max_num_seqs", "4")
            .discovered_labels(HashMap::from([
                ("dp_size".to_string(), "4".to_string()),
                ("max_num_seqs".to_string(), "4".to_string()),
            ]))
            .health_config(no_health_check())
            .build(),
    );
    registry
        .register(Arc::clone(&grouped_decode))
        .expect("register grouped-DP decode");

    let stage = pd_stage(Arc::clone(&registry), PdPairingMode::Lenient);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 10),
        Some((10, 4))
    );
    grouped_decode.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 4,
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: 4,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    });
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 10), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 17),
        Some((17, 16))
    );

    let clamped_registry = Arc::new(WorkerRegistry::new());
    clamped_registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:58203",
            WorkerType::Prefill,
            RuntimeType::Vllm,
            ConnectionMode::Grpc,
            Some("NixlConnector"),
            &[],
        )))
        .expect("register prefill for clamp");
    let clamped_decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:58204")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector("NixlConnector")
            .label("dp_size", "4")
            .label("dp_size_local", "4")
            .label("max_num_seqs", "30000")
            .discovered_labels(HashMap::from([
                ("dp_size".to_string(), "4".to_string()),
                ("max_num_seqs".to_string(), "30000".to_string()),
            ]))
            .health_config(no_health_check())
            .build(),
    );
    clamped_registry
        .register(clamped_decode)
        .expect("register clamped grouped-DP decode");
    let clamped_stage = pd_stage(clamped_registry, PdPairingMode::Lenient);
    assert_eq!(
        clamped_stage.widest_decode_short_of(MODEL, None, |_| usize::from(u16::MAX)),
        None
    );
    assert_eq!(
        clamped_stage.widest_decode_short_of(MODEL, None, |_| usize::from(u16::MAX) + 1),
        Some((usize::from(u16::MAX) + 1, usize::from(u16::MAX)))
    );
}

#[test]
fn widest_decode_short_of_updates_grouped_dp_window_from_complete_load_report() {
    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::new(build_worker(
            "grpc://127.0.0.1:58205",
            WorkerType::Prefill,
            RuntimeType::Sglang,
            ConnectionMode::Grpc,
            Some("MooncakeConnector"),
            &[],
        )))
        .expect("register prefill");
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:58206")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector("MooncakeConnector")
            .label("dp_size", "2")
            .label("max_running_requests", "2048")
            .discovered_labels(HashMap::from([
                ("dp_size".to_string(), "2".to_string()),
                ("max_running_requests".to_string(), "2048".to_string()),
            ]))
            .health_config(no_health_check())
            .build(),
    );
    registry
        .register(Arc::clone(&decode))
        .expect("register provisional decode");

    let stage = pd_stage(registry, PdPairingMode::Lenient);
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 4000), None);
    decode.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                max_running_requests: 2048,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                max_running_requests: 1024,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    assert_eq!(stage.widest_decode_short_of(MODEL, None, |_| 3072), None);
    assert_eq!(
        stage.widest_decode_short_of(MODEL, None, |_| 3073),
        Some((3073, 3072))
    );
}
