//! Pairs asked at loads whose overflow view is gone: what the retry decides on, and what its pick
//! is recorded and compared by.

use smg_worker::{
    common_proto::EngineLoad,
    labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
    test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
};
use tokio::time::timeout;

use super::{side_shadows::side_kinds, *};
use crate::document::spec::{PdOverflowSpec, ShadowSpec};

struct Bed {
    host: Host,
    monitor: Arc<WorkerMonitor>,
}

fn overflowing(prefill: &str, edit: impl FnOnce(&mut PolicySpec)) -> PolicySpec {
    let mut document = PolicySpec::pair_presets(prefill, "round_robin").expect("the pair presets");
    document.generation = 3;
    document.plans.pd_pair.overflow = Some(Box::new(PdOverflowSpec::default()));
    edit(&mut document);
    document
}

/// A record of `kv` permille with `waiting` uncached tokens queued.
fn load(kv: u16, waiting: u32) -> EngineLoad {
    EngineLoad {
        token_usage: f64::from(kv) / 1000.0,
        waiting_requests: u32::from(waiting > 0),
        waiting_uncached_tokens: Some(waiting),
        dp_rank_count: Some(1),
        ..EngineLoad::default()
    }
}

impl Bed {
    /// `prefills` workers that take local overflow, and one decode.
    fn under(document: &PolicySpec, prefills: usize) -> Self {
        Self::under_pool(document, prefills, 1)
    }

    fn under_pool(document: &PolicySpec, prefills: usize, decodes: usize) -> Self {
        Self::under_pool_inner(document, prefills, decodes, false).0
    }

    fn under_pool_with_extra(
        document: &PolicySpec,
        prefills: usize,
        decodes: usize,
    ) -> (Self, Arc<dyn Worker>) {
        let (bed, extra) = Self::under_pool_inner(document, prefills, decodes, true);
        (bed, extra.expect("extra worker"))
    }

    fn under_pool_inner(
        document: &PolicySpec,
        prefills: usize,
        decodes: usize,
        with_extra: bool,
    ) -> (Self, Option<Arc<dyn Worker>>) {
        let registry = Arc::new(WorkerRegistry::new());
        let side = |name: &str, worker_type, count| -> Arc<[Arc<dyn Worker>]> {
            let made = (0..count).map(|at| {
                let spec = WorkerSpec {
                    worker_type,
                    connection_mode: ConnectionMode::Grpc,
                    ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
                };
                let worker = <BasicWorkerBuilder>::from_spec(spec)
                    .health_config(no_health_check())
                    .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                    .build();
                worker.set_status(WorkerStatus::Ready);
                let worker: Arc<dyn Worker> = Arc::new(worker);
                registry.register(Arc::clone(&worker)).expect("a free URL");
                worker
            });
            made.collect()
        };
        let prefills = side("prefill", WorkerType::Prefill, prefills);
        let decodes = side("decode", WorkerType::Decode, decodes);
        let extra = with_extra.then(|| side("unrelated", WorkerType::Decode, 1)[0].clone());
        let spec = AppliedSpec::validate(document).expect("a valid document");
        let aware = Arc::new(LoadReaders::Aware);
        (
            Self {
                host: Host::over((spec, Arc::default()), prefills, decodes),
                monitor: Arc::new(WorkerMonitor::new(registry, aware, 1, false, false)),
            },
            extra,
        )
    }

    /// Publishes the decode's record and the prefills' as one report.
    fn publish(&self, decode: u16, prefills: &[EngineLoad]) -> Arc<LoadSnapshot> {
        let now = Instant::now();
        self.monitor
            .apply_pushed_load(&self.host.decodes[0], 0, &load(decode, 0), now);
        for (worker, record) in self.host.prefills.iter().zip(prefills) {
            self.monitor.apply_pushed_load(worker, 0, record, now);
        }
        self.monitor.flush_pushed_for_test();
        self.monitor.load_snapshot()
    }

    fn index(&self, side: PairSide) -> Arc<PoolOverflowIndex> {
        let engine = &self.host.engine;
        let members = engine.members_of(self.host.lists[side.index()].lent());
        let records = members.records(&engine.spec(), engine.clock());
        Arc::clone(records.overflow_index().expect("an overflow index"))
    }

    /// Leaves the decodes' view covering `kept` and not the report between them.
    fn decodes_skip_between(&self, kept: [&Arc<LoadSnapshot>; 2]) {
        let index = self.index(PairSide::Decode);
        let [first, second] = kept.map(|loads| {
            let view = index.snapshot_for(&self.host.decodes, Some(loads));
            view.expect("the decodes' view")
        });
        assert!(Arc::ptr_eq(&first, &second), "one view covers both");
    }

    fn decide(
        &self,
        loads: &Arc<LoadSnapshot>,
        hashes: Option<&PromptHashes>,
        now: Instant,
    ) -> Decision {
        let decodes = u32::try_from(self.host.decodes.len()).expect("decode count");
        let classes = every(self.host.prefills.len(), decodes);
        let mut asks = self.host.asks(&classes, false);
        asks.0.facts = facts();
        if let Some(hashes) = hashes {
            hashes.write_to(&mut asks.0.facts);
        }
        asks.0.constraints.allow_local_overflow = true;
        asks.2 = Some(Arc::clone(loads));
        leased(&self.host, &asks, now).decision
    }
}

/// The local side of the pick and its first place.
fn taken(decision: &Decision) -> (Option<PairSide>, u32) {
    let pick = decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    (pick.local_side(), first.position)
}

#[tokio::test]
async fn a_retired_pair_never_retries_on_older_loads() {
    let bed = Bed::under(&overflowing("round_robin", |_| {}), 1);
    let older = bed.publish(800, &[load(100, 0)]);
    let asked = bed.publish(100, &[load(800, 0)]);
    let newer = bed.publish(800, &[load(200, 0)]);
    bed.decodes_skip_between([&older, &newer]);
    let prefills = bed.index(PairSide::Prefill);
    assert!(prefills
        .snapshot_for(&bed.host.prefills, Some(&asked))
        .is_some());

    // Only `newer` and `older` put the prefill under its ceiling with the decodes surging.
    let now = Instant::now();
    let forward = bed.decide(&asked, None, now);
    assert_eq!(taken(&forward), (Some(PairSide::Prefill), 0));

    let bed = Bed::under(&overflowing("round_robin", |_| {}), 1);
    let older = bed.publish(800, &[load(100, 0)]);
    let asked = bed.publish(100, &[load(800, 0)]);
    let newer = bed.publish(800, &[load(800, 0)]);
    bed.decodes_skip_between([&older, &newer]);
    let stays = bed.decide(&asked, None, now);
    assert_eq!(
        taken(&stays),
        (None, 0),
        "the newest prefill report is full"
    );
    // The monitor moves on and nobody holds `newer`: only `older` is left behind the decodes' view.
    drop((newer, bed.publish(800, &[load(800, 0)])));
    let stays = bed.decide(&asked, None, now);
    assert_eq!(taken(&stays), (None, 0), "answered at its own loads");
    drop(older);
}

#[tokio::test]
async fn a_retired_pair_behind_a_feed_retries_on_the_loads_every_stage_heard() {
    let bed = Bed::under(&overflowing("round_robin", |_| {}), 2);
    let first = bed.publish(800, &[load(100, 0), load(500, 0)]);
    let asked = bed.publish(100, &[load(100, 0), load(500, 0)]);
    let heard = bed.publish(800, &[load(200, 0), load(500, 0)]);
    bed.decodes_skip_between([&first, &heard]);
    let engine = &bed.host.engine;
    engine.set_loads(bed.monitor.subscribe());
    let ran = timeout(Duration::from_millis(1), engine.run()).await;
    assert!(ran.is_err(), "the task runs until it is dropped");

    // The indexes read a report before the stages hear it.
    let unheard = bed.publish(900, &[load(500, 0), load(100, 0)]);
    for side in PairSide::BOTH {
        bed.index(side).sync_loads(&unheard);
    }
    let decision = bed.decide(&asked, None, Instant::now());
    assert_eq!(taken(&decision), (Some(PairSide::Prefill), 0));

    // A feed that has kept nothing yet leaves the ask at its own loads.
    let bed = Bed::under(&overflowing("round_robin", |_| {}), 1);
    bed.host.engine.set_loads(bed.monitor.subscribe());
    let first = bed.publish(800, &[load(100, 0)]);
    let asked = bed.publish(100, &[load(100, 0)]);
    let unheard = bed.publish(800, &[load(200, 0)]);
    bed.decodes_skip_between([&first, &unheard]);
    let decision = bed.decide(&asked, None, Instant::now());
    assert_eq!(taken(&decision), (None, 0));
}

#[tokio::test]
async fn a_retried_picks_prefix_is_recorded_at_its_worker() {
    let bed = Bed::under(&overflowing("cache_aware", |_| {}), 2);
    let first = bed.publish(800, &[load(100, 0), load(500, 0)]);
    let asked = bed.publish(100, &[load(100, 0), load(500, 0)]);
    let newer = bed.publish(800, &[load(500, 0), load(100, 0)]);
    bed.decodes_skip_between([&first, &newer]);
    let hashes = prompt(&bed.host, 1_000);
    let recorded = || -> Vec<WorkerId> {
        let held = bed.host.engine.affinity().held();
        held.into_iter().flat_map(|(_, workers)| workers).collect()
    };
    assert_eq!(recorded(), []);

    let warm = bed.decide(&asked, Some(&hashes), Instant::now());
    assert_eq!(taken(&warm), (Some(PairSide::Prefill), 1));
    assert_eq!(recorded(), [worker_id(bed.host.prefills[1].as_ref())]);
    let again = bed.decide(&newer, Some(&hashes), Instant::now());
    let overlap = again.pick().expect("a pick").overlap();
    assert_eq!((overlap.blocks, overlap.of), (4, 4));
}

/// `least_load` prefills beside a shadow of the same profile.
fn shadowed() -> PolicySpec {
    overflowing("least_load", |document| {
        let named = "prefill-next".to_owned();
        let twin = document.profiles["prefill"].clone();
        document.profiles.insert(named.clone(), twin);
        let sides = [("prefill".to_owned(), named)].into();
        document.bindings[0].compare = Some(ShadowSpec::Sides(sides));
    })
}

#[tokio::test]
async fn a_retried_pairs_shadow_reads_the_loads_that_decided() {
    let bed = Bed::under(&shadowed(), 2);
    let first = bed.publish(800, &[load(900, 0), load(900, 9_000)]);
    let asked = bed.publish(100, &[load(900, 0), load(900, 9_000)]);
    let newer = bed.publish(800, &[load(900, 9_000), load(900, 0)]);
    bed.decodes_skip_between([&first, &newer]);

    let decision = bed.decide(&asked, None, Instant::now());
    assert_eq!(
        taken(&decision),
        (None, 1),
        "no prefill is under its ceiling"
    );
    // At the loads asked with, the shadow would take the other prefill.
    assert_eq!(side_kinds(&bed.host), [[1, 0, 0, 0], [0; 4]]);
}

#[tokio::test]
async fn a_local_picks_shadow_is_skipped() {
    let bed = Bed::under(&shadowed(), 2);
    let first = bed.publish(800, &[load(100, 0), load(500, 0)]);
    let asked = bed.publish(100, &[load(100, 0), load(500, 0)]);
    let newer = bed.publish(800, &[load(500, 0), load(100, 0)]);
    bed.decodes_skip_between([&first, &newer]);
    let local = (Some(PairSide::Prefill), 1);
    for (loads, skipped) in [(&asked, 1), (&newer, 2)] {
        let decision = bed.decide(loads, None, Instant::now());
        assert_eq!(taken(&decision), local);
        assert_eq!(side_kinds(&bed.host), [[0, 0, 0, skipped], [0; 4]]);
    }
}

#[tokio::test]
async fn a_retry_counts_a_send_its_loads_estimate_once() {
    let bed = Bed::under(&overflowing("least_load", |_| {}), 3);
    let full = |waiting| load(900, waiting);
    let first = bed.publish(800, &[full(0), full(0), full(0)]);
    let asked = bed.publish(100, &[full(0), full(0), full(0)]);
    assert!(!asked.has_placeholder_waiting());

    let sent_at = Instant::now() + Duration::from_secs(5);
    let heard_at = sent_at + Duration::from_millis(5);
    let engine = &bed.host.engine;
    let to = Target {
        id: worker_id(bed.host.prefills[0].as_ref()),
        ..Target::default()
    };
    let lease = Lease {
        issued_micros: engine.clock().micros(sent_at),
        tokens: 4_000,
        ..Lease::default()
    };
    let spec = engine.spec();
    spec.engine().on_dispatched(&lease, &to, Side::Prefill, 0);
    // The estimate holds the 4k-token send, so the first prefill owes 4k and not 8k.
    let estimate = EngineLoad {
        dp_rank_count: Some(0),
        dp_rank_mask: Some(0b1),
        waiting_requests: 0,
        ..full(4_000)
    };
    for (worker, record) in bed
        .host
        .prefills
        .iter()
        .zip([estimate, full(6_000), full(6_000)])
    {
        bed.monitor.apply_pushed_load(worker, 0, &record, heard_at);
    }
    let newer = bed.publish(800, &[]);
    assert!(newer.has_placeholder_waiting());
    bed.decodes_skip_between([&first, &newer]);

    let now = heard_at + Duration::from_millis(10);
    let decision = bed.decide(&asked, None, now);
    assert_eq!(
        taken(&decision),
        (None, 0),
        "no prefill is under its ceiling"
    );
}

#[tokio::test]
async fn a_retired_pair_retries_on_a_live_interior_generation() {
    let bed = Bed::under_pool(&overflowing("round_robin", |_| {}), 2, 33);
    let now = Instant::now();
    for worker in bed.host.decodes.iter() {
        bed.monitor.apply_pushed_load(worker, 0, &load(800, 0), now);
    }
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[0], 0, &load(100, 0), now);
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[1], 0, &load(900, 0), now);
    bed.monitor.flush_pushed_for_test();
    let gen1 = bed.monitor.load_snapshot();

    let gen2 = bed.publish(900, &[]);
    let gen3 = bed.publish(800, &[]);
    // Interior gen4 flips target eligibility to prefill-1; gen5 flips it back to prefill-0.
    let push_prefills = |p0: u16, p1: u16| {
        bed.monitor
            .apply_pushed_load(&bed.host.prefills[0], 0, &load(p0, 0), now);
        bed.monitor
            .apply_pushed_load(&bed.host.prefills[1], 0, &load(p1, 0), now);
        bed.monitor.flush_pushed_for_test();
        bed.monitor.load_snapshot()
    };
    let gen4 = push_prefills(900, 150);
    let gen5 = push_prefills(100, 900);

    let prefills = bed.index(PairSide::Prefill);
    let decodes = bed.index(PairSide::Decode);
    for loads in [&gen1, &gen3, &gen5, &gen4] {
        assert!(decodes
            .snapshot_for(&bed.host.decodes, Some(loads))
            .is_some());
    }
    assert!(prefills
        .snapshot_for(&bed.host.prefills, Some(&gen4))
        .is_some());
    let _gen6 = push_prefills(250, 900);
    drop((gen3, gen5));

    // Hold prefill's update lock so gen5 (changing prefills) is rejected on prefills; retry must
    // select live interior gen4 (covered on both pools) and overflow specifically to prefill-1.
    let _prefill_lock = prefills.lock_update_for_test();
    let decision = bed.decide(&gen2, None, now);
    assert_eq!(
        taken(&decision),
        (Some(PairSide::Prefill), 1),
        "retry must decide on live interior gen4 (prefill-1) rather than gen5 (prefill-0) or fallback"
    );
    drop((_prefill_lock, gen1, gen4));
}

#[tokio::test]
async fn an_unpolled_feed_keeps_a_covered_interior_match_when_sources_are_full() {
    let bed = Bed::under_pool(&overflowing("round_robin", |_| {}), 1, 33);
    bed.host.engine.set_loads(bed.monitor.subscribe());
    let now = Instant::now();
    for worker in bed.host.decodes.iter() {
        bed.monitor.apply_pushed_load(worker, 0, &load(800, 0), now);
    }
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[0], 0, &load(100, 0), now);
    bed.monitor.flush_pushed_for_test();
    let mut pinned = vec![bed.monitor.load_snapshot()];
    for step in 1..33u16 {
        bed.monitor
            .apply_pushed_load(&bed.host.prefills[0], 0, &load(100 + step, 0), now);
        bed.monitor.flush_pushed_for_test();
        pinned.push(bed.monitor.load_snapshot());
    }
    let gen_mid = {
        bed.monitor
            .apply_pushed_load(&bed.host.prefills[0], 0, &load(150, 0), now);
        bed.monitor.flush_pushed_for_test();
        bed.monitor.load_snapshot()
    };
    let gen_tail = {
        bed.monitor
            .apply_pushed_load(&bed.host.prefills[0], 0, &load(151, 0), now);
        bed.monitor.flush_pushed_for_test();
        bed.monitor.load_snapshot()
    };
    let decodes = bed.index(PairSide::Decode);
    for g in pinned.iter().chain(std::iter::once(&gen_tail)) {
        assert!(decodes.snapshot_for(&bed.host.decodes, Some(g)).is_some());
    }

    let decision = bed.decide(&gen_mid, None, now);
    assert_eq!(
        taken(&decision),
        (Some(PairSide::Prefill), 0),
        "covered interior generation must match instead of retiring when the feed cannot retry"
    );
    drop((pinned, gen_mid, gen_tail));
}

#[tokio::test]
async fn a_retired_pair_retries_on_the_newest_mutually_usable_generation() {
    let bed = Bed::under_pool(&overflowing("round_robin", |_| {}), 2, 33);
    let now = Instant::now();
    for worker in bed.host.decodes.iter() {
        bed.monitor.apply_pushed_load(worker, 0, &load(800, 0), now);
    }
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[0], 0, &load(100, 0), now);
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[1], 0, &load(900, 0), now);
    bed.monitor.flush_pushed_for_test();
    let gen1 = bed.monitor.load_snapshot();

    // Only gen2 makes prefill-1 eligible; gen3 is skipped by decode and gen4 favors prefill-0.
    let gen2 = bed.publish(800, &[load(900, 0), load(120, 0)]);
    let gen3 = bed.publish(900, &[load(140, 0), load(900, 0)]);
    let gen4 = bed.publish(800, &[load(160, 0), load(900, 0)]);

    let prefills = bed.index(PairSide::Prefill);
    let decodes = bed.index(PairSide::Decode);
    for g in [&gen2, &gen3] {
        assert!(prefills.snapshot_for(&bed.host.prefills, Some(g)).is_some());
    }
    for g in [&gen2, &gen4] {
        assert!(decodes.snapshot_for(&bed.host.decodes, Some(g)).is_some());
    }
    let _gen5 = bed.publish(800, &[load(180, 0), load(900, 0)]);
    drop(gen4);

    // Hold prefill's update lock so gen4 (changing prefills) is blocked on prefills; retry must
    // skip gen4 and decode-retired gen3 and decide on mutually usable gen2 (prefill-1).
    let _prefill_lock = prefills.lock_update_for_test();
    let decision = bed.decide(&gen1, None, now);
    assert_eq!(
        taken(&decision),
        (Some(PairSide::Prefill), 1),
        "retry must decide on mutually usable gen2 (prefill-1) instead of gen4 or decode-skipped gen3"
    );
    drop((_prefill_lock, gen1, gen2, gen3));
}

#[tokio::test]
async fn a_retired_pair_retries_after_source_truncation_drops_newer_handles() {
    let (bed, extra) = Bed::under_pool_with_extra(&overflowing("round_robin", |_| {}), 1, 33);
    let now = Instant::now();
    for worker in bed.host.decodes.iter() {
        bed.monitor.apply_pushed_load(worker, 0, &load(800, 0), now);
    }
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[0], 0, &load(100, 0), now);
    bed.monitor.flush_pushed_for_test();
    let gen1 = bed.monitor.load_snapshot();

    // Advance past gen1 on both pools, then pin and index G2..=G35 via unrelated updates.
    bed.monitor
        .apply_pushed_load(&bed.host.prefills[0], 0, &load(110, 0), now);
    bed.monitor.flush_pushed_for_test();
    let mut gens = vec![bed.monitor.load_snapshot()];
    for step in 1..=33u16 {
        bed.monitor
            .apply_pushed_load(&extra, 0, &load(100 + step, 0), now);
        bed.monitor.flush_pushed_for_test();
        gens.push(bed.monitor.load_snapshot());
    }
    let prefills = bed.index(PairSide::Prefill);
    let decodes = bed.index(PairSide::Decode);
    for g in &gens {
        assert!(prefills.snapshot_for(&bed.host.prefills, Some(g)).is_some());
        assert!(decodes.snapshot_for(&bed.host.decodes, Some(g)).is_some());
    }
    // Advance publisher without indexing G36, then drop G2 and G4..=G35 (keeping only G3).
    bed.monitor.apply_pushed_load(&extra, 0, &load(500, 0), now);
    bed.monitor.flush_pushed_for_test();
    let _gen36 = bed.monitor.load_snapshot();
    let gen3 = gens.swap_remove(1);
    drop(gens);

    let decision = bed.decide(&gen1, None, now);
    assert_eq!(
        taken(&decision),
        (Some(PairSide::Prefill), 0),
        "feedless retry must detect 33-decode surge even after source truncation drops newer handles"
    );
    drop((gen1, gen3));
}
