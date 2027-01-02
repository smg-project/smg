use std::{
    collections::HashMap,
    sync::atomic::{AtomicU32, Ordering},
    time::Duration,
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, SchedulerLoadSnapshot, WorkerLoadResponse},
};
use smg_grand_central::document::{DecodePick, PolicySpec};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType, MORIIO_CONNECTOR};

use super::{
    tests::{engine_on, pairs_of, pd_registry, supplied_with, MODEL},
    *,
};
use crate::{
    config::RouterConfig,
    routers::{
        common::prefill_admission::{PrefillAdmission, PrefillAdmissionAttempt},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

struct CountingAdmission<'a, A: PairAdmission> {
    inner: &'a A,
    asked_capacity: AtomicU32,
    asked_room: AtomicU32,
}

impl<'a, A: PairAdmission> CountingAdmission<'a, A> {
    fn new(inner: &'a A) -> Self {
        Self {
            inner,
            asked_capacity: AtomicU32::new(0),
            asked_room: AtomicU32::new(0),
        }
    }

    fn asked(&self) -> (u32, u32) {
        (
            self.asked_capacity.load(Ordering::Relaxed),
            self.asked_room.load(Ordering::Relaxed),
        )
    }
}

impl<A: PairAdmission> fmt::Debug for CountingAdmission<'_, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CountingAdmission")
            .field("inner", self.inner)
            .finish()
    }
}

impl<A: PairAdmission> PairAdmission for CountingAdmission<'_, A> {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.asked_capacity.fetch_add(1, Ordering::Relaxed);
        self.inner.has_capacity(prefill)
    }

    fn has_room(&self, decode: usize) -> bool {
        self.asked_room.fetch_add(1, Ordering::Relaxed);
        self.inner.has_room(decode)
    }

    fn open_sides(&self) -> (bool, bool) {
        self.inner.open_sides()
    }

    fn waits_for_room(&self, prefill: usize, decode: usize) -> bool {
        self.inner.waits_for_room(prefill, decode)
    }
}

fn pair_engine(decode_pick: DecodePick) -> PolicyRegistry {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.plans.pd_pair.decode = decode_pick;
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(&policies, spec.expect("hosted pair spec"));
    policies
}

fn decode_with_window(url: &str, window: Option<u16>) -> Arc<dyn Worker> {
    decode_with_runtime(url, RuntimeType::Vllm, window)
}

fn decode_with_runtime(url: &str, runtime: RuntimeType, window: Option<u16>) -> Arc<dyn Worker> {
    decode_with_connector(url, runtime, "NixlConnector", window)
}

fn decode_with_connector(
    url: &str,
    runtime: RuntimeType,
    connector: &str,
    window: Option<u16>,
) -> Arc<dyn Worker> {
    pair_side(url, WorkerType::Decode, runtime, connector, window)
}

fn pair_side(
    url: &str,
    worker_type: WorkerType,
    runtime: RuntimeType,
    connector: &str,
    window: Option<u16>,
) -> Arc<dyn Worker> {
    let mut labels = HashMap::new();
    if let Some(window) = window {
        labels.insert("max_running_requests".to_owned(), window.to_string());
    }
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .kv_connector(connector)
            .labels(labels)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn scan_with<A: PairAdmission>(
    engine: &'static InProcess,
    pairs: &PdPairIndex,
    admission: &A,
) -> (u32, u32) {
    let counting = CountingAdmission::new(admission);
    let ([prefill, decode], classes) = pairs.lent();
    let lists = PairLists::of(prefill, decode, classes, &counting);
    let inputs = PlacementInputs::default();
    let request = place_request(
        MODEL,
        WorkerLists::Pair(lists),
        &inputs,
        &[],
        None,
        Stated::nothing(),
    );
    engine.place(&request).expect("scan places a pair");
    counting.asked()
}

#[tokio::test]
async fn scan_skips_open_sides_on_pair_and_claimed_gates() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:3", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:4", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:3", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:4", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = pair_engine(DecodePick::WithPrefill);
    let engine = policies.engine().expect("engine on");
    let pairs = pairs_of(&registry, &policies);
    let ([prefill, decode], _) = pairs.lent();
    let claimed_guard = WorkerLoadGuard::with_key(Arc::clone(&decode.workers[0]), None);

    {
        let _off = pd_admission::disable_for_thread(true);
        let gates = PairGates {
            retained: None,
            prefills: prefill.workers,
            decodes: decode.workers,
            capacity: None,
            one_decode_room: OneDecodeRoom::Never,
            pair_wait_filter: None,
        };
        let claimed = ClaimedGates {
            gates: &gates,
            claimed: &claimed_guard,
        };
        assert_eq!(gates.open_sides(), (true, true));
        assert_eq!(claimed.open_sides(), (true, true));
        assert_eq!(scan_with(engine, &pairs, &gates), (0, 0));
        assert_eq!(scan_with(engine, &pairs, &claimed), (0, 0));
    }

    {
        let _on = pd_admission::disable_for_thread(false);
        let gates = PairGates {
            retained: None,
            prefills: prefill.workers,
            decodes: decode.workers,
            capacity: None,
            one_decode_room: OneDecodeRoom::Never,
            pair_wait_filter: None,
        };
        let claimed = ClaimedGates {
            gates: &gates,
            claimed: &claimed_guard,
        };
        assert_eq!(gates.open_sides(), (true, false));
        assert_eq!(claimed.open_sides(), (true, false));
        assert_eq!(scan_with(engine, &pairs, &gates), (0, 4));
        assert_eq!(scan_with(engine, &pairs, &claimed), (0, 4));
    }

    let admission = PrefillAdmission::new(2, 4, Duration::from_secs(1));
    let _admitted = admission
        .admit(None, |capacity| {
            {
                let _off = pd_admission::disable_for_thread(true);
                let gates = PairGates {
                    retained: None,
                    prefills: prefill.workers,
                    decodes: decode.workers,
                    capacity: Some(capacity),
                    one_decode_room: OneDecodeRoom::Never,
                    pair_wait_filter: None,
                };
                assert_eq!(gates.open_sides(), (false, true));
                assert_eq!(scan_with(engine, &pairs, &gates), (4, 0));
            }
            {
                let _on = pd_admission::disable_for_thread(false);
                let gates = PairGates {
                    retained: None,
                    prefills: prefill.workers,
                    decodes: decode.workers,
                    capacity: Some(capacity),
                    one_decode_room: OneDecodeRoom::Never,
                    pair_wait_filter: None,
                };
                assert_eq!(gates.open_sides(), (false, false));
                assert_eq!(scan_with(engine, &pairs, &gates), (4, 4));
            }
            capacity.select(Arc::clone(&prefill.workers[0]), ())
        })
        .await
        .expect("admits with capacity");
}

#[tokio::test]
async fn a_side_with_one_refusing_gate_refuses_only_that_worker() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
    ]);
    let d1 = decode_with_window("grpc://d:1", Some(1));
    let d2 = decode_with_window("grpc://d:2", Some(1));
    registry.register(Arc::clone(&d1)).expect("d1 registers");
    registry.register(Arc::clone(&d2)).expect("d2 registers");
    let policies = pair_engine(DecodePick::AfterPrefill);
    let pairs = pairs_of(&registry, &policies);

    let p1 = registry.get_by_url("grpc://p:1").expect("p1");
    p1.increment_load();
    let admission = PrefillAdmission::new(1, 4, Duration::from_secs(1));
    for _ in 0..3 {
        let admitted = admission
            .admit(None, |capacity| {
                let _off = pd_admission::disable_for_thread(true);
                match select_pair(
                    &registry,
                    &policies,
                    MODEL,
                    &pairs,
                    None,
                    Some(capacity),
                    PlacementInputs::default(),
                    Stated::nothing,
                    None,
                ) {
                    Ok(pair) => {
                        let worker = Arc::clone(pair.prefill.worker());
                        capacity.select(worker, pair)
                    }
                    Err(_) => PrefillAdmissionAttempt::AtCapacity,
                }
            })
            .await
            .expect("prefill 2 has capacity");
        assert_eq!(admitted.selected.prefill.url(), "grpc://p:2");
    }
    p1.decrement_load();

    let _on = pd_admission::disable_for_thread(false);
    assert!(d1.try_admit_pd(1, 1));
    for _ in 0..3 {
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("decode 2 has room");
        assert_eq!(pair.decode.url(), "grpc://d:2");
    }

    d1.release_pd(1);
    let pairs_again = || pairs_of(&registry, &policies);
    {
        let first = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("first pick (claimed)");
        let chosen = Arc::clone(first.decode.worker());
        assert!(chosen.try_admit_pd(1, 1));
        drop(first.prefill.guard(None));
        let ahead = first.decode.ahead(None);
        let (moved, guard) = decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs_again,
            None,
            PlacementInputs::default(),
            &first.decode,
            ahead,
            true,
        );
        assert!(
            moved.is_none(),
            "claimed full decode stays eligible when alternate is free"
        );
        drop(first.decode.sent(guard));
        chosen.release_pd(1);
    }
    {
        let first = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("first pick (unclaimed)");
        let chosen = Arc::clone(first.decode.worker());
        let expected_alt = if chosen.url() == "grpc://d:1" {
            "grpc://d:2"
        } else {
            "grpc://d:1"
        };
        assert!(chosen.try_admit_pd(1, 1));
        drop(first.prefill.guard(None));
        let ahead = first.decode.ahead(None);
        let (moved, guard) = decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs_again,
            None,
            PlacementInputs::default(),
            &first.decode,
            ahead,
            false,
        );
        let moved = moved.expect("unclaimed full decode moves to free alternate");
        assert_eq!(moved.url(), expected_alt);
        drop(moved.sent(guard));
        chosen.release_pd(1);
    }
}

#[tokio::test]
async fn a_side_that_closes_between_two_decisions_is_checked_on_the_second() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
    ]);
    let d1 = decode_with_window("grpc://d:1", Some(1));
    let d2 = decode_with_window("grpc://d:2", Some(1));
    registry.register(Arc::clone(&d1)).expect("d1 registers");
    registry.register(Arc::clone(&d2)).expect("d2 registers");
    let policies = pair_engine(DecodePick::WithPrefill);
    let pairs = pairs_of(&registry, &policies);

    assert!(d1.try_admit_pd(1, 1));
    {
        let _off = pd_admission::disable_for_thread(true);
        let ([prefill, decode], _) = pairs.lent();
        let gates = PairGates {
            retained: None,
            prefills: prefill.workers,
            decodes: decode.workers,
            capacity: None,
            one_decode_room: OneDecodeRoom::Never,
            pair_wait_filter: None,
        };
        assert_eq!(gates.open_sides(), (true, true));
        assert!(
            (0..decode.workers.len()).all(|at| gates.has_room(at)),
            "open decode side agrees with every per-worker has_room, full decode included"
        );
        let mut seen = [0, 1].map(|_| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("decode gate off")
            .decode
            .url()
            .to_owned()
        });
        seen.sort();
        assert_eq!(seen, ["grpc://d:1", "grpc://d:2"]);
    }

    {
        let _on = pd_admission::disable_for_thread(false);
        for _ in 0..3 {
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("d2 stays open");
            assert_eq!(pair.decode.url(), "grpc://d:2");
        }
    }
    d1.release_pd(1);

    let p1 = registry.get_by_url("grpc://p:1").expect("p1");
    p1.increment_load();
    {
        let _off = pd_admission::disable_for_thread(true);
        let ([prefill, decode], _) = pairs.lent();
        let gates = PairGates {
            retained: None,
            prefills: prefill.workers,
            decodes: decode.workers,
            capacity: None,
            one_decode_room: OneDecodeRoom::Never,
            pair_wait_filter: None,
        };
        assert_eq!(gates.open_sides(), (true, true));
        assert!(
            (0..prefill.workers.len()).all(|at| gates.has_capacity(at)),
            "open prefill side agrees with every per-worker has_capacity, loaded prefill included"
        );
        let mut seen = [0, 1].map(|_| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("prefill open")
            .prefill
            .url()
            .to_owned()
        });
        seen.sort();
        assert_eq!(seen, ["grpc://p:1", "grpc://p:2"]);
    }
    let admission = PrefillAdmission::new(1, 4, Duration::from_secs(1));
    let admitted = admission
        .admit(None, |capacity| {
            let _off = pd_admission::disable_for_thread(true);
            match select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                Some(capacity),
                PlacementInputs::default(),
                Stated::nothing,
                None,
            ) {
                Ok(pair) => {
                    let worker = Arc::clone(pair.prefill.worker());
                    capacity.select(worker, pair)
                }
                Err(_) => PrefillAdmissionAttempt::AtCapacity,
            }
        })
        .await
        .expect("p2 has capacity");
    assert_eq!(admitted.selected.prefill.url(), "grpc://p:2");
    p1.decrement_load();

    let dynamic_registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let dynamic_policies = pair_engine(DecodePick::WithPrefill);
    let dynamic_pairs = pairs_of(&dynamic_registry, &dynamic_policies);
    let _on = pd_admission::disable_for_thread(false);
    let ([prefill, decode], _) = dynamic_pairs.lent();
    let gates = PairGates {
        retained: None,
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: None,
        one_decode_room: OneDecodeRoom::Never,
        pair_wait_filter: None,
    };
    assert_eq!(gates.open_sides(), (true, false));

    let dyn_d1 = dynamic_registry.get_by_url("grpc://d:1").expect("dyn d1");
    dyn_d1.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            max_running_requests: 1,
            ..Default::default()
        }],
        ..Default::default()
    });
    assert!(dyn_d1.try_admit_pd(1, 1));
    let full = decode
        .workers
        .iter()
        .position(|d| Arc::ptr_eq(d, &dyn_d1))
        .unwrap();
    let mut pinned = PairGates {
        retained: Some([0, full as u32]),
        ..gates
    };
    assert!(!pinned.has_room(full));
    pinned.retained = Some([0, (1 - full) as u32]);
    assert!(pinned.has_room(full), "a retry skips unrelated windows");
    for _ in 0..3 {
        let pair = select_pair(
            &dynamic_registry,
            &dynamic_policies,
            MODEL,
            &dynamic_pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("dyn d2 has room");
        assert_eq!(pair.decode.url(), "grpc://d:2");
    }
    dyn_d1.release_pd(1);
}

#[test]
fn pair_and_claimed_gates_follow_admission_wait() {
    let registry = pd_registry(&[("grpc://p:1", WorkerType::Prefill, Some("NixlConnector"))]);
    for (url, runtime) in [
        ("grpc://p:3", RuntimeType::Sglang),
        ("grpc://p:4", RuntimeType::Trtllm),
    ] {
        registry
            .register(pair_side(
                url,
                WorkerType::Prefill,
                runtime,
                "NixlConnector",
                None,
            ))
            .expect("prefill registers");
    }
    registry
        .register(decode_with_runtime(
            "grpc://d:1",
            RuntimeType::Vllm,
            Some(1),
        ))
        .expect("d1 registers");
    registry
        .register(decode_with_runtime("grpc://d:2", RuntimeType::Vllm, None))
        .expect("d2 registers");
    registry
        .register(decode_with_runtime(
            "grpc://d:3",
            RuntimeType::Sglang,
            Some(1),
        ))
        .expect("d3 registers");
    registry
        .register(decode_with_runtime(
            "grpc://d:4",
            RuntimeType::Trtllm,
            Some(1),
        ))
        .expect("d4 registers");
    let policies = pair_engine(DecodePick::WithPrefill);
    let pairs = pairs_of(&registry, &policies);
    let ([prefill, decode], _) = pairs.lent();
    let idx = |url: &str| {
        decode
            .workers
            .iter()
            .position(|worker| worker.url() == url)
            .expect("worker index")
    };
    let [vllm, sglang, trtllm] = ["grpc://p:1", "grpc://p:3", "grpc://p:4"].map(|url| {
        prefill
            .workers
            .iter()
            .position(|worker| worker.url() == url)
            .expect("prefill index")
    });
    let vllm_bounded = idx("grpc://d:1");
    let windowless = idx("grpc://d:2");
    let sglang_bounded = idx("grpc://d:3");
    let trtllm_bounded = idx("grpc://d:4");
    let claimed_guard = WorkerLoadGuard::with_key(Arc::clone(&decode.workers[vllm_bounded]), None);
    let gates = PairGates {
        retained: None,
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: None,
        one_decode_room: OneDecodeRoom::Always,
        pair_wait_filter: None,
    };
    let claimed = ClaimedGates {
        gates: &gates,
        claimed: &claimed_guard,
    };
    let counted = CountingAdmission::new(&claimed);

    let _on = pd_admission::disable_for_thread(false);
    let _outer = pd_admission::wait_for_thread(Duration::from_secs(30));
    assert!(gates.waits_for_room(vllm, vllm_bounded));
    assert!(claimed.waits_for_room(vllm, vllm_bounded));
    assert!(counted.waits_for_room(vllm, vllm_bounded));
    assert!(gates.waits_for_room(sglang, sglang_bounded));
    assert!(!gates.waits_for_room(vllm, windowless));
    assert!(!claimed.waits_for_room(vllm, windowless));
    assert!(!gates.waits_for_room(trtllm, trtllm_bounded));
    assert!(!claimed.waits_for_room(trtllm, trtllm_bounded));
    assert!(!gates.waits_for_room(vllm, decode.workers.len()));
    {
        let _inner = pd_admission::wait_for_thread(Duration::ZERO);
        assert!(!gates.waits_for_room(vllm, vllm_bounded));
        assert!(!claimed.waits_for_room(vllm, vllm_bounded));
        assert!(!counted.waits_for_room(vllm, vllm_bounded));
    }
    assert_eq!(pd_admission::admission_wait(), Duration::from_secs(30));
    assert!(gates.waits_for_room(vllm, vllm_bounded));
    assert!(claimed.waits_for_room(vllm, vllm_bounded));
    assert!(counted.waits_for_room(vllm, vllm_bounded));

    let never_waits = PairGates {
        retained: None,
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: None,
        one_decode_room: OneDecodeRoom::Never,
        pair_wait_filter: None,
    };
    let claimed_never = ClaimedGates {
        gates: &never_waits,
        claimed: &claimed_guard,
    };
    assert!(!never_waits.waits_for_room(vllm, vllm_bounded));
    assert!(!claimed_never.waits_for_room(vllm, vllm_bounded));
    assert!(!never_waits.waits_for_room(sglang, sglang_bounded));
}

#[test]
fn a_pair_with_a_moriio_side_never_waits_for_room() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some(MORIIO_CONNECTOR)),
    ]);
    for (url, connector) in [
        ("grpc://d:1", "NixlConnector"),
        ("grpc://d:2", MORIIO_CONNECTOR),
    ] {
        registry
            .register(decode_with_connector(
                url,
                RuntimeType::Vllm,
                connector,
                Some(1),
            ))
            .expect("decode registers");
    }
    let policies = pair_engine(DecodePick::WithPrefill);
    let pairs = pairs_of(&registry, &policies);
    let ([prefill, decode], _) = pairs.lent();
    let at = |workers: &[Arc<dyn Worker>], url: &str| {
        workers
            .iter()
            .position(|worker| worker.url() == url)
            .expect("worker index")
    };
    let [nixl_prefill, moriio_prefill] =
        ["grpc://p:1", "grpc://p:2"].map(|url| at(prefill.workers, url));
    let [nixl_decode, moriio_decode] =
        ["grpc://d:1", "grpc://d:2"].map(|url| at(decode.workers, url));
    let gates = PairGates {
        retained: None,
        prefills: prefill.workers,
        decodes: decode.workers,
        capacity: None,
        one_decode_room: OneDecodeRoom::Always,
        pair_wait_filter: None,
    };

    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
    assert!(gates.waits_for_room(nixl_prefill, nixl_decode));
    assert!(
        !gates.waits_for_room(nixl_prefill, moriio_decode),
        "a MoRIIO decode"
    );
    assert!(
        !gates.waits_for_room(moriio_prefill, nixl_decode),
        "a MoRIIO prefill"
    );
}

#[test]
fn a_pair_waits_for_room_only_on_one_runtime_that_dispatch_takes_from_its_prefill() {
    const RUNTIMES: [RuntimeType; 5] = [
        RuntimeType::Unspecified,
        RuntimeType::Vllm,
        RuntimeType::Sglang,
        RuntimeType::TokenSpeed,
        RuntimeType::Trtllm,
    ];
    let side = |role: &str, worker_type: WorkerType, window: Option<u16>| -> Vec<Arc<dyn Worker>> {
        let of = |runtime: RuntimeType| {
            let url = format!("grpc://{role}-{}:1", runtime.as_str());
            pair_side(&url, worker_type, runtime, "NixlConnector", window)
        };
        RUNTIMES.into_iter().map(of).collect()
    };
    let prefills = side("p", WorkerType::Prefill, None);
    let decodes = side("d", WorkerType::Decode, Some(1));
    let waits = |one_decode_room: OneDecodeRoom, pair_wait_filter: Option<PairWaitFilter<'_>>| {
        let gates = PairGates {
            retained: None,
            prefills: &prefills,
            decodes: &decodes,
            capacity: None,
            one_decode_room,
            pair_wait_filter,
        };
        let mut waits = Vec::new();
        for (at, prefill) in RUNTIMES.into_iter().enumerate() {
            for (decode_at, decode) in RUNTIMES.into_iter().enumerate() {
                if gates.waits_for_room(at, decode_at) {
                    waits.push((prefill, decode));
                }
            }
        }
        waits
    };

    let _on = pd_admission::disable_for_thread(false);
    let _wait = pd_admission::wait_for_thread(Duration::from_secs(30));
    let dispatched = [
        RuntimeType::Vllm,
        RuntimeType::Sglang,
        RuntimeType::TokenSpeed,
    ];
    let one_room = dispatched.map(|runtime| (runtime, runtime));
    assert_eq!(waits(OneDecodeRoom::Always, None), one_room);
    assert_eq!(waits(OneDecodeRoom::Sequential, None), one_room[..1]);
    assert_eq!(waits(OneDecodeRoom::RendezvousEncode, None), one_room[2..]);
    assert_eq!(waits(OneDecodeRoom::Never, None), []);
    let no_sglang =
        |p: &dyn Worker, _: &dyn Worker| p.metadata().spec.runtime_type != RuntimeType::Sglang;
    assert_eq!(
        waits(OneDecodeRoom::Always, Some(&no_sglang)),
        [one_room[0], one_room[2]]
    );
}
