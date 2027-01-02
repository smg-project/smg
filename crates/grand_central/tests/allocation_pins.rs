//! Counts only the calling thread's allocations; scorers and pickers must allocate nothing per
//! decision after the first of that size.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

#[path = "allocation_pins/bucket_cut.rs"]
mod bucket_cut;
#[path = "allocation_pins/byte_bounds.rs"]
mod byte_bounds;
#[cfg(feature = "in-process")]
#[path = "allocation_pins/peer_source.rs"]
mod peer_source;
#[path = "allocation_pins/warmup_slice_over_cap.rs"]
mod warmup_slice_over_cap;

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    time::{Duration, Instant},
};

use common::counting_alloc::{calls, Counting};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec, PRESETS},
    engine::{
        AffinityFacts, AffinityHolder, AffinityRows, Candidate, Constraints, Engine, Engines,
        Filter, Identity, LiftedVeto, LoadRow, PairPools, PoolFacts, RequestFacts, Scratch,
        SignalSource, Target, WorkerId,
    },
    stages::{Lifecycle, NotTried, StageRegistry},
    store::{
        identity, GatewayId, Hand, LeaseRecord, LeaseState, MembershipChange, MemoryStore,
        PickRecord, Position, Registrant, WorkerFacts, WorkerRow, WorkerStatus,
    },
    tracking::{Dispatch, Lease, LeaseId, Outcome, Said, Side, TransportClass},
};

thread_local! {
    static FREES: Cell<usize> = const { Cell::new(0) };
}

fn frees() -> usize {
    FREES.with(Cell::get)
}

thread_local! {
    static ASKED: Cell<usize> = const { Cell::new(0) };
    static GIVEN: Cell<usize> = const { Cell::new(0) };
    static BASE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

/// Net bytes requested by this thread, excluding allocator size-class rounding.
fn bytes_held() -> usize {
    ASKED.with(Cell::get).wrapping_sub(GIVEN.with(Cell::get))
}

#[cfg(feature = "in-process")]
fn bytes_asked() -> usize {
    ASKED.with(Cell::get)
}

#[cfg(feature = "in-process")]
fn peak_bytes_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    BASE.with(|base| base.set(bytes_held()));
    PEAK.with(|peak| peak.set(0));
    let out = work();
    (out, PEAK.with(Cell::get))
}

fn note_peak() {
    let delta = bytes_held().wrapping_sub(BASE.with(Cell::get));
    if delta < usize::MAX / 2 {
        PEAK.with(|peak| {
            if delta > peak.get() {
                peak.set(delta);
            }
        });
    }
}

fn stepped(count: &'static std::thread::LocalKey<Cell<usize>>, bytes: usize) {
    count.with(|count| count.set(count.get().wrapping_add(bytes)));
}

struct CountingFrees(Counting);

#[expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a decision freed"
)]
unsafe impl GlobalAlloc for CountingFrees {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        stepped(&ASKED, layout.size());
        note_peak();
        // SAFETY: the same layout contract as the caller's, forwarded to the allocator counted over.
        unsafe { self.0.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        stepped(&ASKED, layout.size());
        note_peak();
        // SAFETY: the same layout contract as the caller's.
        unsafe { self.0.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        FREES.with(|frees| frees.set(frees.get() + 1));
        stepped(&GIVEN, layout.size());
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { self.0.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        stepped(&ASKED, new_size);
        stepped(&GIVEN, layout.size());
        note_peak();
        // SAFETY: `ptr` came from `alloc` with this layout; the caller upholds `new_size`.
        unsafe { self.0.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingFrees = CountingFrees(Counting(System));

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

fn fleet(n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(1_000 + u64::from(i));
            row.health.healthy = i % 6 != 5;
            row.in_flight = i % 7;
            row.load = Some({
                let mut load = LoadRow::default();
                load.running = i % 5;
                load.queued = i % 3;
                load.kv_usage_permille = (i * 37 % 900) as u16;
                load.live_rate = 1_000 + i * 13 % 3_000;
                load.report_age_ms = 5;
                load.source = SignalSource::Events;
                load
            });
            row.load_sampled_at_micros = 990_000 + u64::from(i % 9) * 1_000;
            row
        })
        .collect()
}

fn engine_of(preset: &str) -> Engine {
    PolicySpec::preset(preset)
        .expect("a preset of this build")
        .validate()
        .expect("a preset validates")
}

fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.prompt_tokens = 512;
    facts.seed = seed;
    facts.now_micros = 1_000_000;
    facts
}

fn pool(n: u32) -> PoolFacts<'static> {
    let mut pool = PoolFacts::default();
    pool.pool_size = n;
    pool.generation = 1;
    pool
}

#[test]
fn a_decision_after_the_first_allocates_nothing_for_any_preset() {
    for preset in PRESETS {
        let engine = engine_of(preset);
        for n in [64u32, 512] {
            let view = fleet(n);
            let cx = Constraints::default();
            let mut scratch = Scratch::new();
            engine
                .decide(&facts(1), &pool(n), &view, &cx, &mut scratch)
                .pick()
                .expect("the fleet routes");
            let (decision, allocations) =
                allocations_during(|| engine.decide(&facts(2), &pool(n), &view, &cx, &mut scratch));
            assert!(decision.pick().is_some(), "{preset} at {n} routes");
            assert_eq!(allocations, 0, "{preset} at {n}: a decision allocated");
        }
    }
}

#[test]
fn a_least_cost_decision_after_the_first_allocates_nothing() {
    let profile = serde_yaml::from_str(
        "filter: [healthy]\nscore: [{least-cost: {terms: {load.running: 7, load.queued: 13, sent.requests: 3, sent.tokens: 1}, unreported: {over-least: {request_cost: 11}}}}]\npick: best",
    )
    .expect("a least-cost profile");
    let engine = PolicySpec::new([("p".to_string(), profile)].into())
        .validate()
        .expect("the profile validates");
    let n = 512;
    let mut view = fleet(n);
    for (i, row) in (0u32..).zip(&mut view) {
        row.health.healthy = true;
        if i.is_multiple_of(3) {
            row.load = None;
        }
    }
    let mut lease = Lease::default();
    lease.issued_micros = 1_000_000;
    lease.tokens = 512;
    for row in &view {
        let mut target = Target::default();
        target.position = row.position;
        target.id = row.id;
        target.dp_rank = row.dp_rank;
        target.pair = None;
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let pool = pool(n);
    assert!(engine
        .decide(&facts(1), &pool, &view, &cx, &mut scratch)
        .pick()
        .is_some());
    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool, &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(allocations, 0);
}

#[test]
fn a_decision_under_a_has_room_rule_allocates_nothing_after_the_first() {
    for picker in ["round-robin", "random"] {
        let profile = serde_yaml::from_str(&format!(
            "filter: [healthy, {{has-room: {{used: {{load.running: 1, load.queued: 1, request.prompt_tokens: 1, sent.tokens: 1}}, capacity_per_worker: 2000, headroom: 0.05}}}}]\npick: {picker}",
        ))
        .expect("a profile with the rule");
        let engine = PolicySpec::new([("p".to_string(), profile)].into())
            .validate()
            .expect("the profile validates");
        let n = 512;
        let mut view = fleet(n);
        for (i, row) in (0u32..).zip(&mut view) {
            row.health.healthy = true;
            if i.is_multiple_of(3) {
                row.load = None;
            }
        }
        let mut lease = Lease::default();
        lease.issued_micros = 1_000_000;
        lease.tokens = 512;
        for row in &view {
            let mut target = Target::default();
            target.position = row.position;
            target.id = row.id;
            target.dp_rank = row.dp_rank;
            target.pair = None;
            engine.on_dispatched(&lease, &target, Side::Single, 0);
        }
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let pool = pool(n);
        assert!(engine
            .decide(&facts(1), &pool, &view, &cx, &mut scratch)
            .pick()
            .is_some());
        let (decision, allocations) =
            allocations_during(|| engine.decide(&facts(2), &pool, &view, &cx, &mut scratch));
        assert!(decision.pick().is_some());
        assert_eq!(allocations, 0, "{picker}");
    }
}

#[test]
fn scorer_stage_does_not_reallocate_when_survivors_drop_into_batched_range() {
    let filters = [
        ("foldable", "[healthy]"),
        (
            "non-foldable",
            "[healthy, {has-room: {used: {load.running: 1, load.queued: 1}, capacity_per_worker: 2000, headroom: 0.05}}]",
        ),
    ];
    for (label, filter) in filters {
        let profile = serde_yaml::from_str(&format!(
            "filter: {filter}\nscore: [least-requests, fewest-sessions, least-load, kv-pressure, session-affinity]\npick: best",
        ))
        .expect("a five-scorer profile");
        let engine = PolicySpec::new([("p".to_string(), profile)].into())
            .validate()
            .expect("the profile validates");
        let n = 2049;
        let mut view = fleet(n);
        for row in &mut view {
            row.health.healthy = true;
        }
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let pool = pool(n);
        assert!(engine
            .decide(&facts(1), &pool, &view, &cx, &mut scratch)
            .pick()
            .is_some());
        view[0].health.healthy = false;
        let (decision, allocations) =
            allocations_during(|| engine.decide(&facts(2), &pool, &view, &cx, &mut scratch));
        assert!(decision.pick().is_some(), "{label} picks");
        assert_eq!(
            allocations, 0,
            "{label}: 2049 -> 2048 survivor drop reallocated stage"
        );
    }
}

#[test]
fn soft_filter_backup_does_not_allocate_when_intact_pool_loses_a_row() {
    let profile = serde_yaml::from_str(
        "filter: [healthy, {has-room: {used: {load.running: 1, load.queued: 1}, capacity_per_worker: 2000, headroom: 0.05}}]\npick: best",
    )
    .expect("a non-foldable soft-filter profile");
    let engine = PolicySpec::new([("p".to_string(), profile)].into())
        .validate()
        .expect("the profile validates");
    let n = 512;
    let mut view = fleet(n);
    for row in &mut view {
        row.health.healthy = true;
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let pool = pool(n);
    assert!(engine
        .decide(&facts(1), &pool, &view, &cx, &mut scratch)
        .pick()
        .is_some());
    view[0].health.healthy = false;
    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool, &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(
        allocations, 0,
        "intact -> non-intact soft filter allocated before_soft"
    );
}

#[test]
fn pair_overload_fallback_does_not_reallocate_decode_stage_when_survivors_drop() {
    let mut spec = PolicySpec::pair_presets("least_load", "least_load").expect("the pair spec");
    spec.profiles.insert(
        "decode".to_string(),
        serde_yaml::from_str(
            "filter: [healthy, not-overloaded]\nscore: [least-requests, fewest-sessions, least-load, kv-pressure, session-affinity]\npick: best",
        )
        .expect("a five-scorer decode profile"),
    );
    let engine = spec.validate().expect("the pair engine");
    let mut prefills = fleet(4);
    for p in &mut prefills {
        p.health.healthy = true;
        p.health.overloaded = true;
        p.pair_class = 1;
        p.has_capacity = true;
    }
    let mut decodes = fleet(2049);
    for d in &mut decodes {
        d.health.healthy = true;
        d.health.overloaded = false;
        d.pair_class = 1;
        d.has_room = true;
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let total = prefills.len() as u32 + decodes.len() as u32;
    let first = {
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        engine.decide_pair(&facts(1), &pool(total), pools, &cx, &cx, &mut scratch)
    };
    let first_pick = first.pick().expect("PD overload fallback picks");
    assert_eq!(first_pick.trace.lifted, LiftedVeto::Overload);
    decodes[0].health.healthy = false;
    let (decision, allocations) = allocations_during(|| {
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        engine.decide_pair(&facts(2), &pool(total), pools, &cx, &cx, &mut scratch)
    });
    let second_pick = decision.pick().expect("PD overload fallback picks again");
    assert_eq!(second_pick.trace.lifted, LiftedVeto::Overload);
    assert_eq!(
        allocations, 0,
        "PD overload fallback 2049 -> 2048 decode drop reallocated stage"
    );
}

#[test]
fn a_decision_by_rank_after_the_first_allocates_nothing() {
    let mut bare = PolicySpec::preset("cache_aware").expect("a preset");
    for profile in bare.profiles.values_mut() {
        profile
            .filter
            .retain(|entry| !matches!(entry.name(), "not-tried" | "has-room"));
    }
    let engines = [
        (true, engine_of("cache_aware")),
        (false, bare.validate().expect("the document validates")),
    ];
    for (soft, engine, n) in engines
        .iter()
        .flat_map(|(soft, engine)| [(*soft, engine, 64u32), (*soft, engine, 512)])
    {
        let mut view = fleet(n);
        for (step, row) in (0u32..).zip(view.iter_mut().step_by(8)) {
            row.role = smg_grand_central::engine::Role::Prefill;
            row.in_flight = 0;
            if let Some(load) = row.load.as_mut() {
                load.running = 1;
                load.queued = 0;
                load.kv_usage_permille = 100;
                load.live_rate = 20_000 + step;
            }
        }
        // In a full pass the long queue masks rate differences of one token per second.
        if let Some(load) = view[1].load.as_mut() {
            load.queued = 200;
        }
        let fastest = [n - 8, n - 16, n - 24, n - 32];
        let column = |blocks: u32| -> Vec<AffinityFacts> {
            (0..n)
                .map(|i| {
                    let mut affinity = AffinityFacts::default();
                    affinity.overlap_blocks = if i % 8 == 0 { blocks } else { 0 };
                    affinity
                })
                .collect()
        };
        let (cold, held) = (column(0), column(4));
        let mut holder = AffinityHolder::default();
        holder.row = 0;
        holder.overlap_blocks = 4;
        holder.predicted_blocks = 0;
        let names = [holder];
        let firsts = [
            (
                {
                    let mut request_facts = facts(1);
                    request_facts.affinity = &cold;
                    request_facts
                },
                true,
            ),
            (
                {
                    let mut request_facts = facts(1);
                    request_facts.named = Some({
                        let mut affinity_rows = AffinityRows::default();
                        affinity_rows.holders = &names;
                        affinity_rows
                    });
                    request_facts
                },
                true,
            ),
            (
                {
                    let mut request_facts = facts(1);
                    request_facts.affinity = &cold;
                    request_facts
                },
                false,
            ),
        ];
        let mut said = pool(n);
        said.reported = true;
        let unsaid = pool(n);
        let cx = Constraints::default();
        for (order, (first, reported)) in firsts.iter().enumerate() {
            let mut scratch = Scratch::new();
            let of_first = if *reported { &said } else { &unsaid };
            engine
                .decide(first, of_first, &view, &cx, &mut scratch)
                .pick()
                .expect("the fleet routes");
            let mut second = facts(2);
            second.affinity = &held;
            let (decision, allocations) =
                allocations_during(|| engine.decide(&second, &said, &view, &cx, &mut scratch));
            let pick = decision.pick().expect("the fleet routes");
            let targets: Vec<u32> = pick.targets.iter().map(|target| target.position).collect();
            assert_eq!(
                targets, fastest,
                "soft {soft} at {n}, order {order}: the fastest holders, in their order"
            );
            assert_eq!(
                allocations, 0,
                "soft {soft} at {n}, order {order}: a decision by rank allocated"
            );
            let (_, again) =
                allocations_during(|| engine.decide(&second, &said, &view, &cx, &mut scratch));
            assert_eq!(
                again, 0,
                "soft {soft} at {n}, order {order}: the next decision by rank allocated"
            );
        }
    }
}

#[test]
fn a_decision_after_a_soft_filter_fallback_allocates_nothing() {
    let engine = engine_of("round_robin");
    let view = fleet(64);
    let tried: Vec<WorkerId> = view
        .iter()
        .filter(|c| c.health.healthy)
        .map(|c| c.id)
        .collect();
    let mut first = facts(1);
    first.tried = &tried;
    let mut next = facts(2);
    next.tried = &tried;
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    engine
        .decide(&first, &pool(64), &view, &cx, &mut scratch)
        .pick()
        .expect("the restored survivors route");
    let (decision, allocations) =
        allocations_during(|| engine.decide(&next, &pool(64), &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(allocations, 0, "the decision after a fallback allocated");
}

#[test]
fn a_decision_with_large_exclusions_allocates_nothing_after_the_first() {
    let engine = engine_of("least_load");
    let view = fleet(512);
    let mut excluded: Vec<WorkerId> = view.iter().take(128).map(|c| c.id).collect();
    let mut tried: Vec<WorkerId> = view.iter().skip(128).take(64).map(|c| c.id).collect();
    let mut scratch = Scratch::new();

    {
        let mut req = facts(1);
        req.tried = &tried;
        let mut cx = Constraints::default();
        cx.excluded = &excluded[4..];
        engine
            .decide(&req, &pool(512), &view, &cx, &mut scratch)
            .pick()
            .expect("untried survivors remain");
    }
    {
        let mut req = facts(1);
        req.tried = &tried;
        let mut cx = Constraints::default();
        cx.excluded = &excluded;
        engine
            .decide(&req, &pool(512), &view, &cx, &mut scratch)
            .pick()
            .expect("untried survivors remain");
    }

    for (slot, row) in excluded.iter_mut().zip(view.iter().skip(64)) {
        *slot = row.id;
    }
    for (slot, row) in tried.iter_mut().zip(view.iter().skip(256)) {
        *slot = row.id;
    }
    for (seed, ex_len, tr_len) in [(2, 128, 64), (3, 16, 8), (4, 128, 64)] {
        let mut req = facts(seed);
        req.tried = &tried[..tr_len];
        let mut cx = Constraints::default();
        cx.excluded = &excluded[..ex_len];
        let (decision, allocations) =
            allocations_during(|| engine.decide(&req, &pool(512), &view, &cx, &mut scratch));
        assert!(decision.pick().is_some());
        assert_eq!(
            allocations, 0,
            "decision seed={seed} ex={ex_len} tr={tr_len} allocated"
        );
    }
}

#[test]
fn a_veto_lift_and_shed_with_large_exclusions_allocate_nothing_after_the_first() {
    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  main:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: "*" }
    profile: main
    overload: { shed_when_all_vetoed: true }
"#,
    )
    .expect("spec parses");
    let applied = AppliedSpec::validate(&spec).expect("spec validates");
    let mut view = fleet(64);
    for row in &mut view {
        row.health.overloaded = true;
        row.health.stalled = true;
        row.has_capacity = false;
    }
    let places: Vec<u32> = (0..32).collect();
    let tried: Vec<WorkerId> = view.iter().take(16).map(|c| c.id).collect();
    let excluded: Vec<WorkerId> = view.iter().skip(16).take(16).map(|c| c.id).collect();
    let mut scratch = Scratch::new();
    let mut cx = Constraints::default();
    cx.places = Some(&places);
    cx.excluded = &excluded;

    let mut first = facts(1);
    first.tried = &tried;
    assert!(applied
        .engine()
        .decide(&first, &pool(64), &view, &cx, &mut scratch)
        .pick()
        .is_none());

    let mut next = facts(2);
    next.tried = &tried;
    let (decision, allocations) = allocations_during(|| {
        applied
            .engine()
            .decide(&next, &pool(64), &view, &cx, &mut scratch)
    });
    assert!(decision.pick().is_none());
    assert_eq!(allocations, 0, "shed judgment with exclusions allocated");
}

#[test]
fn not_tried_retain_direct_allocates_nothing() {
    let view = fleet(64);
    let tried: Vec<WorkerId> = view.iter().take(8).map(|c| c.id).collect();
    let excluded: Vec<WorkerId> = view.iter().skip(8).take(8).map(|c| c.id).collect();
    let mut req = facts(1);
    req.tried = &tried;
    let mut cx = Constraints::default();
    cx.excluded = &excluded;
    let mut kept: Vec<u32> = (0..64).collect();
    let expected: Vec<u32> = (0..64)
        .filter(|&i| NotTried.keep(&req, &view[i as usize], &cx))
        .collect();

    let ((), allocations) = allocations_during(|| NotTried.retain(&req, &view, &cx, &mut kept));
    assert_eq!(kept, expected);
    assert_eq!(allocations, 0, "direct NotTried::retain allocated");
}

#[test]
fn a_draw_fallback_with_large_exclusions_allocates_nothing_after_draw_warmup() {
    let engine = engine_of("passthrough");
    let view = fleet(64);
    let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
    let mut scratch = Scratch::new();

    {
        let mut req = facts(1);
        req.tried = &ids[48..56];
        let mut cx = Constraints::default();
        cx.excluded = &ids[56..64];
        let first = engine.decide(&req, &pool(64), &view, &cx, &mut scratch);
        let pick = first.pick().expect("draw picks leading ready rows");
        assert_eq!(pick.targets.first().expect("a target").position, 0);
    }

    let mut req = facts(2);
    req.tried = &ids[8..16];
    let mut cx = Constraints::default();
    cx.excluded = &ids[0..8];
    let (decision, allocations) =
        allocations_during(|| engine.decide(&req, &pool(64), &view, &cx, &mut scratch));
    let pick = decision.pick().expect("widened pass picks row 16");
    assert_eq!(pick.targets.first().expect("a target").position, 16);
    assert_eq!(
        allocations, 0,
        "draw fallback to whole pass allocated exclusion storage"
    );
}

#[test]
fn an_engine_draw_fallback_with_large_exclusions_allocates_nothing_after_draw_warmup() {
    let engine = engine_of("power_of_two");
    let mut view = fleet(64);
    for row in &mut view {
        row.health.healthy = true;
    }
    let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
    let listed: Vec<u32> = (0..64).collect();
    let ends: Vec<u32> = (1..=32).map(|e| e * 2).collect();
    let mut engine_pool = pool(64);
    engine_pool.engines = Engines::new(0, &listed, &ends);
    let mut scratch = Scratch::new();

    {
        let mut req = facts(1);
        req.tried = &ids[48..56];
        let mut cx = Constraints::default();
        cx.excluded = &ids[56..64];
        let first = engine.decide(&req, &engine_pool, &view, &cx, &mut scratch);
        assert!(first.pick().is_some(), "engine draw warms up");
    }

    let mut degraded = view.clone();
    for row in &mut degraded[18..] {
        row.health.healthy = false;
    }
    let mut req = facts(2);
    req.tried = &ids[8..16];
    let mut cx = Constraints::default();
    cx.excluded = &ids[0..8];
    let (decision, allocations) =
        allocations_during(|| engine.decide(&req, &engine_pool, &degraded, &cx, &mut scratch));
    let picked = decision
        .pick()
        .expect("widened engine pass picks surviving engine")
        .targets
        .first()
        .expect("a target")
        .position;
    assert!((16..18).contains(&picked));
    assert_eq!(
        allocations, 0,
        "engine draw fallback allocated exclusion storage"
    );
}

#[test]
fn a_draw_without_not_tried_does_not_allocate_exclusion_storage() {
    let profile = serde_yaml::from_str("filter: [healthy]\npick: passthrough")
        .expect("healthy-only passthrough profile");
    let engine = PolicySpec::new([("p".to_string(), profile)].into())
        .validate()
        .expect("the profile validates");
    let view = fleet(64);
    let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
    let mut scratch = Scratch::new();

    let first = engine.decide(
        &facts(1),
        &pool(64),
        &view,
        &Constraints::default(),
        &mut scratch,
    );
    assert!(first.pick().is_some());

    let mut req = facts(2);
    req.tried = &ids[48..56];
    let mut cx = Constraints::default();
    cx.excluded = &ids[56..64];
    let (decision, allocations) =
        allocations_during(|| engine.decide(&req, &pool(64), &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(
        allocations, 0,
        "draw without not-tried allocated exclusion storage"
    );
}

#[test]
fn a_lead_miss_to_lead_hit_with_large_exclusions_allocates_nothing_after_warmup() {
    for (preset, keyed) in [("manual", true), ("least_load", false)] {
        let engine = engine_of(preset);
        let mut view = fleet(8);
        for row in &mut view {
            row.health.healthy = false;
        }
        view[4].health.healthy = true;
        view[7].health.healthy = true;
        let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
        let mut req = facts(1);
        if keyed {
            req.session_key = Identity::hashed(1);
        }
        let mut cx = Constraints::default();
        cx.excluded = &ids[0..5];
        let mut scratch = Scratch::new();

        let first = engine.decide(&req, &pool(8), &view, &cx, &mut scratch);
        let pick = first.pick().expect("row 7 survives");
        assert_eq!(pick.targets.first().expect("a target").position, 7);

        view[4].health.healthy = false;
        view[0].health.healthy = true;
        let (decision, allocations) =
            allocations_during(|| engine.decide(&req, &pool(8), &view, &cx, &mut scratch));
        let pick = decision.pick().expect("row 7 survives");
        assert_eq!(pick.targets.first().expect("a target").position, 7);
        assert_eq!(
            allocations, 0,
            "{preset} (keyed={keyed}): lead miss to lead hit allocated exclusion storage"
        );
    }
}

#[test]
fn a_staged_not_tried_pass_allocates_nothing_when_rows_cross_index_threshold() {
    #[derive(Debug)]
    struct NarrowOnFirst;

    impl Filter for NarrowOnFirst {
        fn name(&self) -> &'static str {
            "narrow-on-first"
        }

        fn soft(&self) -> bool {
            true
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            facts.seed != 1 || c.position < 8
        }
    }

    let mut stages = StageRegistry::builtin();
    stages
        .filter("narrow-on-first", || Box::new(NarrowOnFirst))
        .expect("a free filter name");
    let profile = serde_yaml::from_str(
        "filter: [healthy, narrow-on-first, not-tried]\nscore: [least-load]\npick: best",
    )
    .expect("staged profile");
    let engine = PolicySpec::new([("p".to_string(), profile)].into())
        .validate_in(&stages, &[])
        .expect("staged profile validates");

    let mut view = fleet(16);
    for row in &mut view {
        row.health.healthy = true;
    }
    let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
    let mut cx = Constraints::default();
    cx.excluded = &ids[8..16];
    let mut scratch = Scratch::new();

    let first = engine.decide(&facts(1), &pool(16), &view, &cx, &mut scratch);
    let pick = first.pick().expect("rows 0..8 survive");
    assert!(pick.targets.first().expect("a target").position < 8);

    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool(16), &view, &cx, &mut scratch));
    let pick = decision.pick().expect("rows 0..8 survive");
    assert!(pick.targets.first().expect("a target").position < 8);
    assert_eq!(pick.trace.survivors.get(), Some(8), "`not-tried` ran");
    assert_eq!(
        allocations, 0,
        "staged not-tried allocated exclusion storage when kept rows crossed index threshold"
    );
}

#[test]
fn a_staged_not_tried_pass_allocates_nothing_after_an_emptied_hard_filter() {
    #[derive(Debug)]
    struct NarrowOnFirst;

    impl Filter for NarrowOnFirst {
        fn name(&self) -> &'static str {
            "narrow-on-first"
        }

        fn soft(&self) -> bool {
            true
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            facts.seed != 1 || c.position < 8
        }
    }

    let mut stages = StageRegistry::builtin();
    stages
        .filter("narrow-on-first", || Box::new(NarrowOnFirst))
        .expect("a free filter name");
    let profile = serde_yaml::from_str(
        "filter: [healthy, narrow-on-first, not-tried]\nscore: [least-load]\npick: best",
    )
    .expect("staged profile");
    let engine = PolicySpec::new([("p".to_string(), profile)].into())
        .validate_in(&stages, &[])
        .expect("staged profile validates");

    // A thread's first `least-load` read allocates its reader slot: make it on another scratch.
    let (ready, open) = (fleet(16), Constraints::default());
    let warm = engine.decide(&facts(3), &pool(16), &ready, &open, &mut Scratch::new());
    assert!(warm.pick().is_some(), "the fleet routes");

    let mut view = fleet(16);
    for row in &mut view {
        row.health.healthy = false;
    }
    let ids: Vec<WorkerId> = view.iter().map(|c| c.id).collect();
    let mut cx = Constraints::default();
    cx.excluded = &ids[8..16];
    let mut scratch = Scratch::new();

    let first = engine.decide(&facts(1), &pool(16), &view, &cx, &mut scratch);
    assert!(first.pick().is_none(), "every row is unhealthy");

    for row in &mut view {
        row.health.healthy = true;
    }
    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool(16), &view, &cx, &mut scratch));
    let pick = decision.pick().expect("rows 0..8 survive");
    assert!(pick.targets.first().expect("a target").position < 8);
    assert_eq!(pick.trace.survivors.get(), Some(8), "`not-tried` ran");
    assert_eq!(
        allocations, 0,
        "staged not-tried allocated exclusion storage after an emptied hard filter"
    );
}

#[test]
fn a_decision_over_a_doubted_pool_allocates_nothing_after_the_first() {
    let engine = engine_of("least_load");
    let mut view = fleet(64);
    for row in &mut view {
        row.health.stalled = true;
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    engine
        .decide(&facts(1), &pool(64), &view, &cx, &mut scratch)
        .pick()
        .expect("the doubted fleet routes");
    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool(64), &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(
        allocations, 0,
        "the second decision over a doubted pool allocated"
    );
}

#[test]
fn a_round_robin_decision_over_a_changing_survivor_set_allocates_nothing() {
    let engine = engine_of("round_robin");
    for n in [64u32, 512] {
        let view = fleet(n);
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let mut churn = |seed: u64| {
            let tried = [view[(seed % u64::from(n)) as usize].id];
            let mut f = facts(seed);
            f.tried = &tried;
            engine
                .decide(&f, &pool(n), &view, &cx, &mut scratch)
                .pick()
                .is_some()
        };
        // Row 5 is unhealthy, so excluding it warms up the largest survivor set.
        assert!(churn(5) && churn(1), "round_robin churn at {n} routes");
        let (routed, allocations) = allocations_during(|| (2..66u64).all(&mut churn));
        assert!(routed, "round_robin churn at {n} routes");
        assert_eq!(
            allocations, 0,
            "round_robin churn at {n}: a decision allocated"
        );
    }
}

#[test]
fn the_pass_behind_a_draw_that_keeps_nobody_allocates_nothing() {
    for preset in ["passthrough", "random", "round_robin", "power_of_two"] {
        let engine = engine_of(preset);
        let mut ready = fleet(512);
        for row in &mut ready {
            row.health.healthy = true;
        }
        let mut lone = ready.clone();
        for row in &mut lone {
            row.health.healthy = row.position == 300;
        }
        let cx = Constraints::default();
        let mut scratch = Scratch::new();
        let first = engine.decide(&facts(1), &pool(512), &ready, &cx, &mut scratch);
        assert!(
            first.trace().drew_first(),
            "{preset}: the first decision drew"
        );
        let mut widened = 0;
        for seed in 2..66u64 {
            let (decision, allocations) = allocations_during(|| {
                engine.decide(&facts(seed), &pool(512), &lone, &cx, &mut scratch)
            });
            assert_eq!(allocations, 0, "{preset}: a decision allocated");
            let pick = decision.pick().expect("the lone row routes");
            assert_eq!(pick.targets.first().map(|t| t.position), Some(300));
            widened += u32::from(!pick.trace.drew_first());
        }
        assert!(widened > 0, "{preset}: no decision reached the whole pass");
    }
}

#[test]
fn a_decision_over_credited_rows_allocates_nothing() {
    let engine = engine_of("least_load");
    let view = fleet(512);
    let mut lease = Lease::default();
    lease.issued_micros = 1_000_000;
    lease.tokens = 512;
    for c in &view {
        let mut target = Target::default();
        target.position = c.position;
        target.id = c.id;
        target.dp_rank = c.dp_rank;
        target.pair = None;
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    engine.decide(&facts(1), &pool(512), &view, &cx, &mut scratch);
    let (decision, allocations) =
        allocations_during(|| engine.decide(&facts(2), &pool(512), &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(
        allocations, 0,
        "a decision reading the credit tally allocated"
    );
}

#[test]
fn a_pair_decision_under_a_table_allocates_nothing_after_the_first() {
    let engine = PolicySpec::pair_presets("least_load", "least_load")
        .expect("the pair spec")
        .validate()
        .expect("the engine");
    let mut prefills = fleet(16);
    for p in &mut prefills {
        p.pair_class = p.position % 4 + 1;
        p.has_capacity = true;
    }
    let mut decodes = fleet(64);
    for d in &mut decodes {
        d.pair_class = d.position % 8 + 1;
        d.has_room = true;
    }
    let (ends, classes) = ([2, 4, 6, 8], [1, 5, 2, 6, 3, 7, 4, 8]);
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut decide = |decodes: &[Candidate], seed: u64| {
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = decodes;
        pools.table = smg_grand_central::engine::PairTable::new(&ends, &classes);
        allocations_during(|| {
            engine.decide_pair(&facts(seed), &pool(80), pools, &cx, &cx, &mut scratch)
        })
    };
    assert!(decide(&decodes, 1).0.pick().is_some(), "the pair routes");
    let (decision, allocations) = decide(&decodes, 2);
    assert!(decision.pick().is_some());
    assert_eq!(allocations, 0, "a pair decision under a table allocated");
    for d in &mut decodes {
        d.health.healthy = false;
    }
    assert!(decide(&decodes, 3).0.pick().is_none(), "no decode is up");
    let (decision, allocations) = decide(&decodes, 4);
    assert!(decision.pick().is_none());
    assert_eq!(allocations, 0, "a pair shed under a table allocated");
}

#[test]
fn a_pair_decision_after_the_first_allocates_nothing() {
    let engine = PolicySpec::pair_presets("least_load", "least_load")
        .expect("the pair spec")
        .validate()
        .expect("the engine");
    let mut prefills = fleet(16);
    for p in &mut prefills {
        p.pair_class = p.position % 4 + 1;
        p.has_capacity = true;
    }
    let mut decodes = fleet(64);
    for d in &mut decodes {
        d.pair_class = d.position % 4 + 1;
        d.has_room = true;
    }
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    engine
        .decide_pair(&facts(1), &pool(80), pools, &cx, &cx, &mut scratch)
        .pick()
        .expect("the pair routes");
    let (decision, allocations) = allocations_during(|| {
        engine.decide_pair(&facts(2), &pool(80), pools, &cx, &cx, &mut scratch)
    });
    assert!(decision.pick().is_some());
    assert_eq!(allocations, 0, "a pair decision allocated");
}

fn row_of(facts: WorkerFacts) -> WorkerRow {
    WorkerRow {
        id: identity(&facts.key, facts.incarnation),
        facts,
        status: WorkerStatus::Pending,
        overloaded: false,
        revision: 1,
        admitted_at: Instant::now(),
        maker: Registrant::Control,
    }
}

fn store_of(n: usize) -> (MemoryStore, Vec<WorkerId>) {
    let store = MemoryStore::new();
    let register = |key: String, model: &str| {
        let row = row_of(WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            models: vec![model.to_string()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
        let id = row.id;
        let epoch = MemoryStore::epoch(&store) + 1;
        let registered = MembershipChange::Registered { id };
        store.follow(Position::default(), epoch, registered, Some(row));
        let ready = MembershipChange::StatusChanged {
            id,
            from: WorkerStatus::Pending,
            to: WorkerStatus::Ready,
            overloaded: false,
        };
        store.follow(Position::default(), epoch + 1, ready, None);
        let landed = MemoryStore::epoch(&store);
        assert_eq!(landed, epoch + 1, "the member's two writes landed");
        id
    };
    let ids = (0..n)
        .map(|index| register(format!("http://w{index}:8000"), "m"))
        .collect();
    register("http://other:8000".to_string(), "other");
    (store, ids)
}

#[test]
fn a_lease_filed_dispatched_and_completed_at_the_store_allocates_nothing() {
    const LEASES: u32 = 256;
    const STEP: Duration = Duration::from_millis(50);
    const SPAN: Duration = Duration::from_secs(5);
    for n in [8usize, 64] {
        let (store, ids) = store_of(n);
        let began = Instant::now();
        let gateway = GatewayId(7);
        let hand = Hand::new(gateway);
        let term = MemoryStore::term(&store);
        let life = |request: u32| {
            let now = began + STEP * request;
            let worker = ids[request as usize % n];
            let lease = LeaseId(1 << 63 | u64::from(request));
            let filed = store.issue(LeaseRecord {
                lease: {
                    let mut held_lease = Lease::default();
                    held_lease.id = lease;
                    held_lease
                },
                gateway,
                request: u64::from(request),
                target: worker,
                picked: PickRecord::default(),
                decode: None,
                untold: false,
                term,
                issued_at: now,
                dispatch_deadline: now + SPAN,
                state: LeaseState::ISSUED,
            });
            assert_eq!(filed, Ok(()), "the store files the lease");
            let mut dispatch = Dispatch::default();
            dispatch.target_index = 0;
            dispatch.side = Side::Single;
            dispatch.since_decision_micros = 100;
            store.hand(&hand, lease, Said::Dispatched(dispatch, now));
            let outcome =
                Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, worker);
            store.hand(&hand, lease, Said::Completed(outcome));
            let ended = store.expire(now);
            assert!(ended.is_empty(), "no lease waited out its deadline");
        };
        for request in 0..LEASES {
            life(request);
        }
        assert_eq!(store.live(gateway), 0, "a completed lease left the file");
        let ((), allocations) = allocations_during(|| {
            for request in LEASES..2 * LEASES {
                life(request);
            }
        });
        assert_eq!(store.live(gateway), 0, "a completed lease left the file");
        assert_eq!(allocations, 0, "{n} members: a lease's life allocated");
    }
}

#[test]
fn a_registrations_allocations_do_not_follow_the_fleet() {
    let fewest = |n: usize| {
        let (store, _) = store_of(n);
        // Take the minimum to discount occasional doubling of tables or reused lists.
        let one = |turn: usize| {
            let key = format!("http://new{turn}:8000");
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec!["m".to_string()],
                dp_size: 1,
                ..WorkerFacts::default()
            };
            let row = row_of(facts);
            let epoch = MemoryStore::epoch(&store) + 1;
            let registered = MembershipChange::Registered { id: row.id };
            let counted = allocations_during(|| {
                store.follow(Position::default(), epoch, registered, Some(row));
            });
            let landed = MemoryStore::epoch(&store);
            assert_eq!(landed, epoch, "the registration landed");
            counted.1
        };
        (0..8).map(one).min()
    };
    let (few, many) = (fewest(8), fewest(512));
    assert_eq!(many, few, "a registration's allocations follow the fleet");
}

fn generation(number: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = number;
    AppliedSpec::validate(&document).expect("a preset validates")
}

#[test]
fn a_decision_that_spans_a_write_frees_nothing_on_its_thread() {
    let (store, ids) = store_of(64);
    let gateway = GatewayId(7);
    let until = Some(Instant::now() + Duration::from_secs(7_200));
    let member = |key: String, incarnation: u64| WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation,
        models: vec!["m".to_string()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let follow = |change: MembershipChange, row: Option<WorkerRow>| {
        let epoch = MemoryStore::epoch(&store) + 1;
        store.follow(Position::default(), epoch, change, row);
        let landed = MemoryStore::epoch(&store);
        assert_eq!(landed, epoch, "the store took {change:?}");
    };
    let write = |kind: usize, turn: usize| match kind {
        0 => store.gateway_veto(gateway, ids[10 + turn], until),
        1 => {
            let row = row_of(member(format!("http://new{turn}:8000"), 1));
            follow(MembershipChange::Registered { id: row.id }, Some(row));
        }
        2 => store
            .apply(generation(turn as u64 + 1))
            .expect("above the standing one"),
        3 => follow(MembershipChange::Removed { id: ids[40 + turn] }, None),
        _ => {
            let row = row_of(member(format!("http://w{}:8000", 20 + turn), 2));
            let replaced = MembershipChange::Replaced {
                old: ids[20 + turn],
                new: row.id,
            };
            follow(replaced, Some(row));
        }
    };
    let publishes = |kind: usize| matches!(kind, 0 | 2) || cfg!(feature = "controller");
    for kind in 0..5 {
        for turn in 0..3 {
            let freed = store.deciding(|world| {
                write(kind, turn);
                let standing = store.snapshot();
                let published = !std::ptr::eq(world, &*standing);
                assert_eq!(published, publishes(kind), "write {kind}");
                drop(standing);
                frees()
            });
            assert_eq!(
                frees() - freed,
                0,
                "a decision that spanned write {kind} freed on its thread"
            );
        }
    }
}

#[test]
fn index_keys_that_pass_add_no_allocation_to_a_validation() {
    // Exclude the process's one-time build of the built-in stage registry.
    let first = PolicySpec::preset("round_robin").expect("a preset");
    assert!(first.validate().is_ok(), "the preset validates");
    let allocations = |keys: u32| {
        let mut spec = PolicySpec::preset("round_robin").expect("a preset");
        for key in 0..keys {
            spec.index
                .insert(format!("model-{key:04}*"), Default::default());
        }
        let (engine, allocations) = allocations_during(|| spec.validate());
        assert!(engine.is_ok(), "{keys} keys validate");
        allocations
    };
    assert_eq!(allocations(2_000), allocations(1_000));
}

#[test]
fn a_digest_allocates_nothing() {
    let preset = |name: &str| PolicySpec::preset(name).expect("a preset of this build");
    let mut left_out = preset("power_of_two");
    left_out.view.max_block_hashes = 256;
    let mut stated = preset("power_of_two");
    stated.view.priority.default = 1;
    let documents = PRESETS.iter().map(|name| (*name, preset(name)));
    let documents = documents.chain([("a view left out", left_out), ("a table stated", stated)]);
    for (name, document) in documents {
        let (digest, allocations) = allocations_during(|| document.digest());
        assert!(digest.is_ok(), "{name}");
        assert_eq!(allocations, 0, "{name}");
    }
}

#[test]
fn a_fused_walk_of_one_page_allocates_nothing() {
    let tree = kv_index::TokenTree::new();
    let page = vec![7u32; tree.page_size()];
    let walk = || allocations_during(|| tree.match_and_insert_with(&page, |_| None)).1;
    // The first call interns the tenant an empty tree answers with: unmeasured.
    let _ = walk();
    assert_eq!(walk(), 0);
}

#[cfg(feature = "in-process")]
mod in_process {
    use std::{
        borrow::Cow,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::{Duration, Instant},
    };

    use kv_index::{record_in, PlacementMap};
    use smg_grand_central::{
        document::{AppliedSpec, IndexKind, IndexSpec, PolicySpec, ScoreSpec, ScoreStage},
        engine::{
            CacheIndex, CacheIndexes, Candidate, Decision, InProcess, LentList, ListCell,
            PairAdmission, PairLists, PartnerClasses, Phase, PlaceRequest, PromptEntry,
            RequestFacts, Scorer, Target, TieBand, TokenKey, WorkerLists,
        },
        stages::{Lifecycle, StageRegistry},
        tracking::{
            EventKind, EventSet, Lease, Outcome, PlacementSide, ReleaseReason, Side, TransportClass,
        },
    };
    use smg_worker::{
        identity::{basic::Worker, builder::BasicWorkerBuilder},
        test_support::{no_health_check, ready_worker},
        worker::{WorkerSpec, WorkerStatus, WorkerType},
    };

    use super::{allocations_during, frees};

    pub(super) const MODEL: &str = "m";

    #[derive(Debug, Default)]
    struct Told {
        issued: AtomicUsize,
        dispatched: AtomicUsize,
        completed: AtomicUsize,
        released: AtomicUsize,
    }

    impl Told {
        fn read(&self) -> [usize; 4] {
            [
                &self.issued,
                &self.dispatched,
                &self.completed,
                &self.released,
            ]
            .map(|count| count.load(Ordering::Relaxed))
        }
    }

    #[derive(Debug)]
    struct Hears(Arc<Told>, EventSet);

    impl Lifecycle for Hears {
        fn hears(&self) -> EventSet {
            self.1
        }

        fn on_decision_issued(&self, _: &Lease, _: &Decision) {
            self.0.issued.fetch_add(1, Ordering::Relaxed);
        }

        fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
            self.0.dispatched.fetch_add(1, Ordering::Relaxed);
        }

        fn on_completed(&self, _: &Lease, _: &Outcome) {
            self.0.completed.fetch_add(1, Ordering::Relaxed);
        }

        fn on_released(&self, _: &Lease, _: ReleaseReason) {
            self.0.released.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Scorer for Hears {
        fn name(&self) -> &'static str {
            "hears"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(1.0);
            TieBand::NORMALIZED
        }
    }

    fn engine_of(told: Option<&Arc<Told>>) -> &'static InProcess {
        let document = PolicySpec::preset("round_robin").expect("a preset of this build");
        let hears = told.map(|told| (told, EventSet::LEASE));
        engine_under(document, "round_robin", hears)
    }

    fn engine_under(
        mut document: PolicySpec,
        profile: &str,
        hears: Option<(&Arc<Told>, EventSet)>,
    ) -> &'static InProcess {
        let mut stages = StageRegistry::builtin();
        if let Some((told, takes)) = hears {
            let kept = Arc::clone(told);
            let added = stages.scorer("hears", move || Box::new(Hears(Arc::clone(&kept), takes)));
            added.expect("a free name");
            let profile = document.profiles.get_mut(profile);
            let scorers = &mut profile.expect("the document's profile").score;
            scorers.push(ScoreSpec::from("hears"));
        }
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the stages hold the scorer");
        Box::leak(Box::new(InProcess::new(spec)))
    }

    #[test]
    fn publishing_with_a_routing_summary_allocates_nothing() {
        use smg_grand_central::engine::{FixedFacts, PublishedList};
        #[cfg(feature = "follower")]
        use smg_worker::registry::PoolMemberIndex;
        use smg_worker::runtime::PoolRoutingSummary;

        for n in [8, 64, 512] {
            let workers: Arc<[Arc<dyn Worker>]> = (0..n)
                .map(|i| ready_worker(&format!("http://w{i}:8000"), MODEL))
                .collect();
            let summary = PoolRoutingSummary::from_workers(&workers).expect("basic workers");
            let (list, calls) = allocations_during(|| {
                PublishedList::with_summary(Arc::clone(&workers), Some(Arc::clone(&summary)))
            });
            assert_eq!(calls, 0, "publishing {n} workers");
            assert_eq!(list.workers().len(), n);

            let facts: Box<[FixedFacts]> = vec![FixedFacts::default(); n].into_boxed_slice();
            let (stated, calls) = allocations_during(|| {
                PublishedList::stating_with_summary(
                    Arc::clone(&workers),
                    facts,
                    Some(Arc::clone(&summary)),
                )
            });
            assert_eq!(calls, 0, "publishing stated {n} workers");
            assert_eq!(stated.workers().len(), n);

            #[cfg(feature = "follower")]
            {
                let index = PoolMemberIndex::from_workers(&workers);
                let facts: Box<[FixedFacts]> = vec![FixedFacts::default(); n].into_boxed_slice();
                let (indexed, calls) = allocations_during(|| {
                    PublishedList::stating_with_summary(workers, facts, Some(summary))
                        .with_member_index(Some(index))
                });
                assert_eq!(calls, 0, "publishing stated {n} workers with member index");
                assert_eq!(indexed.workers().len(), n);
                let (pos, pos_calls) = allocations_during(|| {
                    indexed
                        .member_index()
                        .expect("member index")
                        .position_of(indexed.workers(), &indexed.workers()[n - 1])
                });
                assert_eq!(pos, Some(n - 1));
                assert_eq!(
                    pos_calls, 0,
                    "first position_of on {n} indexed workers allocates nothing"
                );
            }
        }
    }

    #[test]
    fn a_new_list_without_admission_allocates_no_liveness_token() {
        use smg_grand_central::engine::PublishedList;
        use smg_worker::runtime::PoolRoutingSummary;

        let (one, two) = (engine_of(None), engine_of(None));
        let workers = ready_list(8);
        let summary = PoolRoutingSummary::from_workers(&workers).expect("basic workers");
        let warm = PublishedList::with_summary(Arc::clone(&workers), Some(Arc::clone(&summary)));
        let warm_req = PlaceRequest::of(MODEL, WorkerLists::Single(warm.lent()));
        assert!(one.place(&warm_req).is_ok());
        assert!(two.place(&warm_req).is_ok());

        // Empty list: no liveness token is allocated on the first or chained Made entry.
        let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
        let warm_empty = PublishedList::new(Arc::clone(&empty));
        let warm_empty_req = PlaceRequest::of(MODEL, WorkerLists::Single(warm_empty.lent()));
        let _ = one.place(&warm_empty_req);
        let _ = two.place(&warm_empty_req);

        let empty_list = PublishedList::new(Arc::clone(&empty));
        let empty_req = PlaceRequest::of(MODEL, WorkerLists::Single(empty_list.lent()));
        let freed_e1 = frees();
        let (_, allocs_e1) = allocations_during(|| one.place(&empty_req));
        let frees_e1 = frees() - freed_e1;
        let freed_e2 = frees();
        let (_, allocs_e2) = allocations_during(|| two.place(&empty_req));
        let frees_e2 = frees() - freed_e2;
        assert_eq!(
            allocs_e1 - frees_e1,
            2,
            "empty unadmitted list must not allocate a liveness token (allocs={allocs_e1}, frees={frees_e1})"
        );
        assert_eq!(
            allocs_e2 - frees_e2,
            2,
            "chained empty unadmitted list must not allocate a liveness token (allocs={allocs_e2}, frees={frees_e2})"
        );
        assert_eq!(
            frees_e2, frees_e1,
            "chaining a second Made entry on an empty list must not allocate and drop a token"
        );

        // 8-worker list matching `list-new/8`: no liveness token on first or chained Made entry.
        let list = PublishedList::with_summary(Arc::clone(&workers), Some(Arc::clone(&summary)));
        let req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        let freed_first = frees();
        let (picked_first, allocs_first) = allocations_during(|| one.place(&req));
        let frees_first = frees() - freed_first;
        assert!(picked_first.is_ok());

        let freed_chained = frees();
        let (picked_chained, allocs_chained) = allocations_during(|| two.place(&req));
        let frees_chained = frees() - freed_chained;
        assert!(picked_chained.is_ok());

        assert_eq!(
            frees_chained, frees_first,
            "chaining a second Made entry must not allocate and drop a throwaway liveness token \
             (first_allocs={allocs_first}, chained_allocs={allocs_chained})"
        );
        assert_eq!(
            allocs_first - frees_first,
            allocs_chained - frees_chained,
            "first and chained unadmitted Made entries must retain the same live allocations"
        );
    }

    #[cfg(feature = "follower")]
    #[test]
    fn an_answer_allocates_a_box_for_a_count_only_where_it_keeps_nothing_else() {
        use smg_grand_central::{engine::ByHost, tracking::Placed};

        let engine = engine_of(None);
        let list: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://w0:8000", MODEL)]);
        let cell = ListCell::default();
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&list, &cell)));
        request.without_controller = Some(ByHost::Late);
        let placement = engine.place(&request).expect("a worker of the list");
        let owed = placement.without_controller();
        assert!(owed.is_some(), "the placement owes its count");
        let worker = Arc::clone(&placement.worker);
        let sent = |key: Option<&str>, owed| {
            let made = || Placed::by_engine(Arc::clone(&worker), None, key).counting(owed);
            let send = || {
                let answer = made();
                answer.take_count().count();
                drop(answer.guard(None));
            };
            allocations_during(send).1
        };
        let rows = || {
            [
                sent(None, None),
                sent(None, owed),
                sent(Some("k"), None),
                sent(Some("k"), owed),
            ]
        };
        rows();
        let rows = rows();
        assert_eq!(
            rows[1],
            rows[0] + 1,
            "a classic pick owing its count: one box"
        );
        assert_eq!(rows[3], rows[2], "a count adds nothing to a box");
    }

    #[cfg(all(feature = "follower", feature = "controller"))]
    #[test]
    fn decode_placed_on_current_handle_allocates_nothing() {
        use std::{
            net::{Ipv4Addr, SocketAddr},
            sync::mpsc,
            thread,
        };

        use smg_grand_central::{
            document::DecodePick,
            engine::{PublishedList, Role},
            service::{
                client::Link,
                controller::{Config, Controller, Listener, Scope, State},
            },
            store::{MemoryStore, Registrant, WorkerFacts},
            worker_host::{Members, Objects},
        };
        use smg_worker::{registry::WorkerRegistry, runtime::PoolRoutingSummary};
        use tokio::{runtime, sync::oneshot};
        use tonic::transport::Endpoint;

        #[derive(Debug)]
        struct Open;
        impl PairAdmission for Open {
            fn has_capacity(&self, _: usize) -> bool {
                true
            }
            fn has_room(&self, _: usize) -> bool {
                true
            }
        }

        let make_spec = || {
            let mut doc =
                PolicySpec::pair_presets("round_robin", "round_robin").expect("pair preset");
            doc.generation = 1;
            doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
            AppliedSpec::validate(&doc).expect("spec validates")
        };
        let roles = [Role::Prefill, Role::Prefill, Role::Decode, Role::Decode];
        let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));

        let fill = move |objects: &Objects<Members>, store: &MemoryStore| {
            for (at, role) in roles.iter().enumerate() {
                let key = format!("http://decode-pin-{at}.fleet:8000");
                let facts = WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    incarnation: 1,
                    role: *role,
                    models: vec![MODEL.to_owned()],
                    dp_size: 1,
                    ..WorkerFacts::default()
                };
                let id = objects
                    .upsert(store, facts, Registrant::Control)
                    .expect("upsert")
                    .id();
                let rev = objects.read_row(id).expect("row").revision;
                objects.connect_row(store, id, rev);
            }
        };

        let (ready_tx, ready_rx) = mpsc::channel();
        let server_spec = make_spec();
        let server_thread = thread::spawn(move || {
            let rt = runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .expect("server rt");
            rt.block_on(async move {
                let listener = |name: &str, scope| {
                    Listener::of(name.to_owned(), loopback(), vec![scope], None)
                };
                let listeners = vec![
                    listener("gateway", Scope::Gateway),
                    listener("control", Scope::Control),
                    listener("replication", Scope::Replication),
                ];
                let mut config =
                    Config::of("alloc-pin-controller".to_owned(), listeners, loopback());
                config.shutdown_settle = Duration::from_millis(10);
                config.load_poll_interval = Duration::from_secs(3_600);
                let mut controller = Controller::bind(config).await.expect("bind");
                controller
                    .identity_as_told("gateway")
                    .expect("gateway listener");
                let store = controller.store();
                store.apply(server_spec).expect("apply spec");
                fill(&controller.workers(), &store);
                let addr = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("gateway addr");
                let mut readiness = controller.readiness();
                let (stop_tx, stop_rx) = oneshot::channel::<()>();
                let serving = controller.serve(async {
                    let _ = stop_rx.await;
                });
                let leads = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    ready_tx.send((addr, stop_tx)).expect("send addr");
                };
                let (served, ()) = tokio::join!(serving, leads);
                served.expect("clean stop");
            });
        });
        let (addr, stop_tx) = ready_rx.recv().expect("controller ready");

        let dials = runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("client rt");
        let link = dials.block_on(async {
            let endpoint = Endpoint::from_shared(format!("http://{addr}")).expect("endpoint");
            Link::connect(endpoint, "alloc-pin-gateway")
                .await
                .expect("link connected")
        });

        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        fill(&objects, &store);
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(make_spec())));

        let all = objects.registry().get_all();
        let prefills: Arc<[Arc<dyn Worker>]> = all
            .iter()
            .filter(|w| *w.worker_type() == WorkerType::Prefill)
            .cloned()
            .collect();
        let decodes: Arc<[Arc<dyn Worker>]> = all
            .iter()
            .filter(|w| *w.worker_type() == WorkerType::Decode)
            .cloned()
            .collect();
        let prefills = PublishedList::with_summary(
            Arc::clone(&prefills),
            PoolRoutingSummary::from_workers(&prefills),
        );
        let decodes = PublishedList::with_summary(
            Arc::clone(&decodes),
            PoolRoutingSummary::from_workers(&decodes),
        );
        let every = [0u32, 1];
        let classes = PartnerClasses::number(2, [&every[..], &every[..]]);
        let wait = Duration::from_secs(10);
        let ok = || Outcome::reported(200, TransportClass::Ok);

        let mut measured = Vec::new();
        for round in 0..8 {
            let lists = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
            request.decode_again = true;
            let asked = engine.place_asked(&link, &objects, &request, wait);
            let placement = dials
                .block_on(asked)
                .place(&request)
                .expect("pair placement");
            let (mut prefill, decode) = placement.kept().sides();
            let mut decode = decode.expect("decode side");
            prefill.sent();
            let until = Instant::now() + wait;
            loop {
                let asked = dials.block_on(decode.decode_asked(&objects, &request, wait));
                let (res, allocs) = allocations_during(|| decode.decode_placed(asked, &request));
                if res.is_ok() {
                    if round >= 4 {
                        measured.push(allocs);
                    }
                    break;
                }
                assert!(Instant::now() < until, "controller accepted decode_asked");
            }
            decode.sent();
            prefill.side_end().reported(ok());
            decode.side_end().reported(ok());
        }

        drop(stop_tx);
        dials.block_on(link.closed());
        server_thread.join().expect("server exited");
        assert!(!measured.is_empty(), "measured decode_placed rounds");
        assert_eq!(
            measured,
            vec![0; measured.len()],
            "decode_placed on current handle must not allocate"
        );
    }

    #[test]
    fn a_held_request_allocates_its_guard_once_and_nothing_with_no_lease() {
        let ok = || Outcome::reported(200, TransportClass::Ok);
        for leased in [false, true] {
            let a_request = usize::from(leased);
            for n in [8usize, 64] {
                let told = Arc::new(Told::default());
                let engine = engine_of(leased.then_some(&told));
                let list: Arc<[Arc<dyn Worker>]> = (0..n)
                    .map(|at| ready_worker(&format!("http://w{at}:8000"), MODEL))
                    .collect();
                let cell = ListCell::default();
                let lent = LentList::of(&list, &cell);
                let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
                let serve = || {
                    let mut placement = engine.place(&request).expect("a worker of the list");
                    assert_eq!(placement.owes_events(), leased);
                    placement.sent(Side::Single);
                    placement.ended(Side::Single, ok());
                };
                let first = engine.place(&request).expect("a worker of the list");
                let tried = [first.id()];
                drop(first);
                let mut again = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
                again.tried = &tried;
                let whole = || {
                    let mut placement = engine.place(&again).expect("a worker of the list");
                    assert_eq!(placement.owes_events(), leased);
                    assert_ne!(placement.id(), tried[0], "the tried worker is passed");
                    placement.sent(Side::Single);
                    placement.ended(Side::Single, ok());
                };
                for _ in 0..2 * n {
                    serve();
                    whole();
                }
                let before = told.read();
                for _ in 0..256 {
                    for road in [&serve as &dyn Fn(), &whole] {
                        let freed = frees();
                        let ((), allocations) = allocations_during(road);
                        let counted = (allocations, frees() - freed);
                        assert_eq!(counted, (a_request, a_request), "{n} workers, {leased}");
                    }
                }
                let (after, each) = (told.read(), 512 * a_request);
                let since = [0, 1, 2, 3].map(|word| after[word] - before[word]);
                assert_eq!(since, [each, each, each, 0], "{n} workers");
            }
        }
        for hears in [false, true] {
            let told = Arc::new(Told::default());
            let document = PolicySpec::pair_presets("round_robin", "round_robin");
            let document = document.expect("the pair presets");
            let takes = hears.then_some((&told, EventSet::LEASE));
            let engine = engine_under(document, "decode", takes);
            let prefills: Arc<[Arc<dyn Worker>]> =
                Arc::from([typed("grpc://prefill:9000", WorkerType::Prefill)]);
            let decodes: Arc<[Arc<dyn Worker>]> =
                Arc::from([typed("grpc://decode:9000", WorkerType::Decode)]);
            let (prefill_cell, decode_cell) = (ListCell::default(), ListCell::default());
            let classes = PartnerClasses::number(1, [&[0_u32][..]]);
            let lists = PairLists::of(
                LentList::of(&prefills, &prefill_cell),
                LentList::of(&decodes, &decode_cell),
                &classes,
                &Open,
            );
            let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
            let guards = usize::from(hears);
            let serve = || {
                let mut placement = engine.place(&request).expect("a pair of the lists");
                assert_eq!(placement.owes_events(), hears, "a pair's lease");
                placement.sent(Side::Prefill);
                placement.sent(Side::Decode);
                placement.ended(Side::Prefill, ok());
                placement.ended(Side::Decode, ok());
            };
            (0..16).for_each(|_| serve());
            let before = told.read();
            for _ in 0..256 {
                let freed = frees();
                let ((), allocations) = allocations_during(serve);
                let counted = (allocations, frees() - freed);
                assert_eq!(counted, (guards, guards), "hears {hears}: a held pair");
            }
            let after = told.read();
            let since = [0, 3].map(|word| after[word] - before[word]);
            assert_eq!(since, [512 * usize::from(hears), 0], "hears {hears}");
        }
    }

    struct LendsMap(Arc<PlacementMap>, AtomicUsize);

    impl CacheIndexes for LendsMap {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn placement_map(&self, _: &str, _: Phase) -> Option<Arc<PlacementMap>> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Some(Arc::clone(&self.0))
        }
    }

    struct Ids<'a>(&'a [u32]);

    impl PromptEntry for Ids<'_> {
        fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
            Some(TokenKey::of(Cow::Borrowed(self.0), 0))
        }
    }

    /// The hash boundaries are in tokens; the zero threshold matches the settings translation.
    fn engine_inside(map: &Arc<PlacementMap>) -> (&'static InProcess, Arc<LendsMap>) {
        let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
        document.view.boundaries = vec![16, 48];
        let mut hashed = IndexSpec::default();
        hashed.kind = IndexKind::Hash;
        document.index.insert("*".to_owned(), hashed);
        let profile = document.profiles.get_mut("cache_aware");
        for stage in &mut profile.expect("the preset's profile").score {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                prefix.threshold = Some(0.0);
            }
        }
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let host = Arc::new(LendsMap(Arc::clone(map), AtomicUsize::new(0)));
        let lent = Arc::clone(&host) as Arc<dyn CacheIndexes>;
        engine.affinity().set_indexes(lent);
        (engine, host)
    }

    pub(super) fn ready_list(n: usize) -> Arc<[Arc<dyn Worker>]> {
        (0..n)
            .map(|at| ready_worker(&format!("http://w{at}:8000"), MODEL))
            .collect()
    }

    fn asking<'a>(ids: &'a [u32], entry: &'a Ids<'a>, lent: LentList<'a>) -> PlaceRequest<'a> {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        request.prompt.tokens = Some(ids);
        request.prompt.entry = Some(entry);
        request
    }

    /// Match the dispatch credit limit between reports. With no load reports, send once past
    /// the limit to the chosen worker before measuring so its send buffer has finished growing.
    const SENDS_KEPT: usize = 8_192;

    const OWED_SEND: usize = 0;

    fn served(
        engine: &'static InProcess,
        request: &PlaceRequest<'_>,
        list: &[Arc<dyn Worker>],
    ) -> usize {
        let mut placement = engine.place(request).expect("a worker of the list");
        assert!(placement.owes_events(), "a count takes its dispatch");
        let went = placement.worker.url();
        let at = list.iter().position(|worker| worker.url() == went);
        placement.sent(Side::Single);
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        at.expect("a worker of the list")
    }

    /// A refresh allocates the table and asks [`LendsMap`] for the map once; the count is dropped
    /// (`None`) if that happens during `work`.
    fn between_tables<T>(host: &LendsMap, work: impl FnOnce() -> T) -> (T, Option<usize>) {
        let asks = host.1.load(Ordering::Relaxed);
        let (answer, counted) = allocations_during(work);
        let read = host.1.load(Ordering::Relaxed) != asks;
        (answer, (!read).then_some(counted))
    }

    fn each_alone(host: &LendsMap, mut work: impl FnMut()) -> Vec<usize> {
        let counted = (0..256).filter_map(|_| between_tables(host, &mut work).1);
        let counted: Vec<usize> = counted.collect();
        let bound = "a table's read fell into more than 64 of 256 runs";
        assert!(counted.len() >= 192, "{bound}");
        counted
    }

    #[test]
    fn an_unleased_owed_send_allocates_nothing_across_profiles_and_threads() {
        use smg_grand_central::document::MANUAL_SESSION_HEADER;

        let ok = || Outcome::reported(200, TransportClass::Ok);
        for preset in ["power_of_two", "least_load"] {
            let document = PolicySpec::preset(preset).expect("a preset of this build");
            let engine = engine_under(document, preset, None);
            let list = ready_list(1);
            let cell = ListCell::default();
            let lent = LentList::of(&list, &cell);
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            for _ in 0..=SENDS_KEPT {
                served(engine, &request, &list);
            }
            for _ in 0..256 {
                let freed = frees();
                let (_, allocations) = allocations_during(|| served(engine, &request, &list));
                assert_eq!(
                    (allocations, frees() - freed),
                    (0, 0),
                    "{preset}: steady-state owed send"
                );
            }
            let mut held = [(); 4].map(|()| {
                let placement = engine.place(&request).expect("a worker of the list");
                assert!(placement.owes_events(), "{preset}: owed send");
                placement
            });
            for placement in &mut held {
                placement.sent(Side::Single);
                placement.ended(Side::Single, ok());
            }
            drop(held);
            for _ in 0..64 {
                let freed = frees();
                let (_, allocations) = allocations_during(|| served(engine, &request, &list));
                assert_eq!(
                    (allocations, frees() - freed),
                    (0, 0),
                    "{preset}: steady-state after burst"
                );
            }
        }

        let manual = PolicySpec::preset("manual").expect("a preset of this build");
        let manual = engine_under(manual, "manual", None);
        let list = ready_list(8);
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let headers = [(MANUAL_SESSION_HEADER, "pin-1")];
        let mut keyed = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        keyed.headers = &headers;
        let mut first = manual.place(&keyed).expect("a worker of the list");
        first.sent(Side::Single);
        first.ended(Side::Single, ok());
        drop(first);
        for _ in 0..16 {
            let mut next = manual.place(&keyed).expect("a worker of the list");
            assert!(next.owes_events(), "settled pin owes its send");
            next.sent(Side::Single);
            next.ended(Side::Single, ok());
        }
        for _ in 0..256 {
            let freed = frees();
            let ((), allocations) = allocations_during(|| {
                let mut next = manual.place(&keyed).expect("a worker of the list");
                assert!(next.owes_events(), "settled pin owes its send");
                next.sent(Side::Single);
                next.ended(Side::Single, ok());
            });
            assert_eq!(
                (allocations, frees() - freed),
                (0, 0),
                "manual settled pin: steady-state owed send"
            );
        }

        use smg_grand_central::engine::DecisionEngine as _;
        let mut pinned_cache = PolicySpec::preset("manual").expect("a preset of this build");
        let cache_aware = PolicySpec::preset("cache_aware").expect("a preset of this build");
        pinned_cache.profiles = cache_aware.profiles;
        pinned_cache.bindings[0].profile = Some("cache_aware".into());
        let pinned_cache = engine_under(pinned_cache, "pinned_cache", None);
        let cache_list = ready_list(8);
        let cache_cell = ListCell::default();
        let cache_lent = LentList::of(&cache_list, &cache_cell);
        let tokens: Vec<u32> = (0..64).collect();
        let hashes = pinned_cache.prompt_hashes(
            MODEL,
            Some(&tokens),
            None,
            smg_grand_central::engine::HashSeeds::PLAIN,
        );
        struct KeyedAsks<'a> {
            request: smg_grand_central::engine::Request<'a>,
            members: LentList<'a>,
        }
        impl smg_grand_central::engine::RequestMaker for KeyedAsks<'_> {
            fn model(&self) -> &str {
                MODEL
            }
            fn make<'w>(&'w self, _: &'w AppliedSpec) -> smg_grand_central::engine::Request<'w> {
                self.request
            }
        }
        impl smg_grand_central::engine::LendsLists for KeyedAsks<'_> {
            fn workers(&self) -> WorkerLists<'_> {
                WorkerLists::Single(self.members)
            }
        }
        let mut pinned_facts = RequestFacts::default();
        pinned_facts.model = MODEL;
        pinned_facts.session_key = smg_grand_central::engine::Identity::plain("pin-1");
        hashes.write_to(&mut pinned_facts);
        let asks = KeyedAsks {
            request: smg_grand_central::engine::Request::of(b"req", pinned_facts),
            members: cache_lent,
        };
        let now = Instant::now();
        let serve_pinned = || {
            let mut guard = smg_grand_central::tracking::DecisionGuard::decide_under(
                pinned_cache,
                smg_grand_central::store::GatewayId::LOCAL,
                &asks,
                now,
            )
            .expect("a decision");
            let target = guard.take(0).expect("a target");
            guard.dispatched(now);
            let mut out = ok();
            out.served = target.id;
            guard.completed(&out, now);
        };
        for _ in 0..=SENDS_KEPT {
            serve_pinned();
        }
        for _ in 0..64 {
            let freed = frees();
            let ((), allocations) = allocations_during(serve_pinned);
            assert_eq!(
                (allocations, frees() - freed),
                (0, 0),
                "keyed cache_aware pin (decide_behind): steady-state must allocate nothing"
            );
        }

        let document = PolicySpec::preset("power_of_two").expect("a preset of this build");
        let engine = engine_under(document, "power_of_two", None);
        let list = ready_list(1);
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        for _ in 0..=SENDS_KEPT {
            served(engine, &request, &list);
        }
        let handed = engine.place(&request).expect("a worker").kept();
        let list_for_thread = Arc::clone(&list);
        std::thread::spawn(move || {
            let cell = ListCell::default();
            let lent = LentList::of(&list_for_thread, &cell);
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            let _ = served(engine, &request, &list_for_thread);
            let mut drain = engine.place(&request).expect("a worker");

            let mut handed = handed;
            handed.sent(Side::Single);
            handed.ended(Side::Single, ok());
            drop(handed);

            let freed = frees();
            let (_, allocations) =
                allocations_during(|| served(engine, &request, &list_for_thread));
            assert_eq!(
                (allocations, frees() - freed),
                (0, 0),
                "receiver thread steady-state after cross-thread drop"
            );

            drain.sent(Side::Single);
            drain.ended(Side::Single, ok());
        })
        .join()
        .expect("receiver joined");
    }

    #[test]
    fn a_request_decided_with_none_made_allocates_its_owed_send_alone() {
        let document = PolicySpec::preset("power_of_two").expect("a preset of this build");
        let engine = engine_under(document, "power_of_two", None);
        let list = ready_list(1);
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        for _ in 0..=SENDS_KEPT {
            served(engine, &request, &list);
        }
        for _ in 0..256 {
            let freed = frees();
            let (_, allocations) = allocations_during(|| served(engine, &request, &list));
            let counted = (allocations, frees() - freed);
            assert_eq!(counted, (OWED_SEND, OWED_SEND), "its owed send, once");
        }
        let classic_serve = || {
            let placed = smg_grand_central::tracking::Placed::from(Arc::clone(&list[0]));
            drop(placed.guard(None));
        };
        let placed_serve = || {
            let placement = engine.place(&request).expect("a worker of the list");
            let placed =
                smg_grand_central::tracking::Placed::try_from(placement).expect("single placement");
            drop(placed.guard(None));
        };
        classic_serve();
        placed_serve();
        let classic_allocs = allocations_during(classic_serve).1;
        for _ in 0..256 {
            let freed = frees();
            let ((), allocations) = allocations_during(placed_serve);
            assert_eq!(
                (allocations, frees() - freed),
                (classic_allocs + OWED_SEND, classic_allocs + OWED_SEND),
                "Placed::try_from adds no side or Kept box over OWED_SEND"
            );
        }
        let pair_serve = || {
            let p0 = smg_grand_central::tracking::Placed::try_from(
                engine.place(&request).expect("a worker of the list"),
            )
            .expect("single placement");
            let p1 = smg_grand_central::tracking::Placed::try_from(
                engine.place(&request).expect("a worker of the list"),
            )
            .expect("single placement");
            let g0 = p0.guard(None);
            let g1 = p1.guard(None);
            drop((g0, g1, p0, p1));
        };
        let freed = frees();
        let ((), allocations) = allocations_during(pair_serve);
        assert_eq!(
            (allocations, frees() - freed),
            (
                2 * (classic_allocs + OWED_SEND) + 1,
                2 * (classic_allocs + OWED_SEND) + 1
            ),
            "second concurrent Placed::try_from allocates and frees its overflow slot without leaking"
        );
        let freed = frees();
        let ((), allocations) = allocations_during(placed_serve);
        assert_eq!(
            (allocations, frees() - freed),
            (classic_allocs + OWED_SEND, classic_allocs + OWED_SEND),
            "thread-local slot stays warm after concurrent burst"
        );
    }

    #[test]
    fn a_power_of_two_placement_under_the_default_overload_limits_allocates_as_classic_does() {
        use smg_grand_central::{
            document::{PolicySettings, RoutingSettings},
            tracking::Placed,
        };

        let settings = RoutingSettings {
            policy: PolicySettings::of_label("power_of_two").expect("a policy"),
            worker_overload_stated: (true, true),
            ..RoutingSettings::default()
        };
        let mut document = settings.policy_document().expect("the settings' document");
        document.generation = 1;
        assert!(!document.admissions.is_empty(), "the protection is on");
        let engine = engine_under(document, "power_of_two", None);
        let list = ready_list(2);
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        let classic = || drop(Placed::from(Arc::clone(&list[0])).guard(None));
        let placed = || {
            let placement = engine.place(&request).expect("a worker of the list");
            let placed = Placed::try_from(placement).expect("a single placement");
            drop(placed.guard(None));
        };
        for _ in 0..3 * SENDS_KEPT {
            placed();
        }
        classic();
        let ((), of_classic) = allocations_during(classic);
        for _ in 0..256 {
            let freed = frees();
            let ((), allocations) = allocations_during(placed);
            let counted = (allocations, frees() - freed);
            assert_eq!(counted, (of_classic, of_classic), "no lease and no end");
        }
    }

    #[test]
    fn a_request_decided_inside_a_lent_placement_map_allocates_its_owed_send_alone() {
        for n in [8usize, 64] {
            let map = Arc::new(PlacementMap::default());
            let (engine, host) = engine_inside(&map);
            let list = ready_list(n);
            let cell = ListCell::default();
            let lent = LentList::of(&list, &cell);
            let ids: Vec<u32> = (0..64).collect();
            let entry = Ids(&ids);
            let request = asking(&ids, &entry, lent);
            let holder = served(engine, &request, &list);
            for _ in 0..SENDS_KEPT {
                assert_eq!(served(engine, &request, &list), holder, "{n} workers");
            }
            assert_eq!(map.len(), 2, "{n} workers: a key for each head");
            let counted = each_alone(&host, || {
                assert_eq!(served(engine, &request, &list), holder);
            });
            let owed = vec![OWED_SEND; counted.len()];
            assert_eq!(counted, owed, "{n} workers: its owed send and no more");
            assert_eq!(map.len(), 2, "{n} workers: no key was added");
        }
    }

    #[test]
    fn a_head_passed_for_the_next_allocates_its_new_holders_write_beside_its_owed_send() {
        let map = Arc::new(PlacementMap::default());
        let (engine, host) = engine_inside(&map);
        let list = ready_list(8);
        let cell = ListCell::default();
        let lent = LentList::of(&list, &cell);
        let prompt = |tail: u32| -> Vec<u32> { (0..16).chain(tail..tail + 48).collect() };
        let ones = [prompt(1_000), prompt(2_000), prompt(3_000)];
        let other = prompt(9_000);
        let firsts = ones.each_ref().map(|one| Ids(one));
        let fourth = Ids(&other);
        let asked = [0, 1, 2].map(|at| asking(&ones[at], &firsts[at], lent));
        let shares = asking(&other, &fourth, lent);
        let left = served(engine, &asked[0], &list);
        for _ in 0..16 {
            for asked in &asked {
                assert_eq!(served(engine, asked, &list), left);
            }
        }
        list[left].set_status(WorkerStatus::NotReady);
        let stays = served(engine, &shares, &list);
        assert_ne!(stays, left);
        for _ in 0..SENDS_KEPT {
            assert_eq!(served(engine, &shares, &list), stays);
        }
        assert_eq!(map.len(), 5, "the shared head and each prompt's own");

        let twin = PlacementMap::default();
        let (now, ttl) = (Instant::now(), Duration::from_secs(3_600));
        let (gone, kept) = (list[left].url(), list[stays].url());
        record_in(&twin, None::<[u32; 2]>, &ones[0], &[16, 48], gone, now, ttl);
        record_in(&twin, None::<[u32; 2]>, &other, &[16, 48], kept, now, ttl);
        let ((), written) = allocations_during(|| {
            record_in(&twin, None::<[u32; 2]>, &ones[0], &[16, 48], kept, now, ttl);
        });
        assert!(written > 0, "a new holder's address is kept");

        let passed = asked.each_ref().map(|asked| {
            let (went, allocations) = between_tables(&host, || served(engine, asked, &list));
            assert_eq!(went, stays, "whether a table was read inside it or not");
            allocations
        });
        let counted: Vec<usize> = passed.into_iter().flatten().collect();
        assert!(!counted.is_empty(), "a table was read inside each request");
        let own = vec![written + OWED_SEND; counted.len()];
        assert_eq!(counted, own, "the decision's own, and its owed send");
        let behind = each_alone(&host, || {
            assert_eq!(served(engine, &asked[0], &list), stays);
        });
        let owed = vec![OWED_SEND; behind.len()];
        assert_eq!(behind, owed, "an owed send each behind the new holder");
        assert_eq!(map.len(), 5, "no key was added");
    }

    fn typed(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type,
            ..WorkerSpec::new(url.to_owned())
        };
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    }

    #[derive(Debug)]
    struct Open;

    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    #[test]
    fn a_side_allocates_nothing_for_an_end_no_stage_takes() {
        let no_end = EventSet::NONE.with(EventKind::Dispatched);
        let report = |side: &PlacementSide, empty: bool| {
            let end = side.side_end();
            assert_eq!(end.is_empty(), empty);
            end.reported(Outcome::reported(200, TransportClass::Ok));
        };
        let pairs = |engine: &'static InProcess, empty: bool| -> usize {
            let prefills: Arc<[Arc<dyn Worker>]> =
                Arc::from([typed("grpc://prefill:9000", WorkerType::Prefill)]);
            let decodes: Arc<[Arc<dyn Worker>]> =
                Arc::from([typed("grpc://decode:9000", WorkerType::Decode)]);
            let (prefill_cell, decode_cell) = (ListCell::default(), ListCell::default());
            let classes = PartnerClasses::number(1, [&[0_u32][..]]);
            let lists = PairLists::of(
                LentList::of(&prefills, &prefill_cell),
                LentList::of(&decodes, &decode_cell),
                &classes,
                &Open,
            );
            let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists));
            let serve = || {
                let placement = engine.place(&request).expect("a pair of the lists");
                let placement = placement.kept();
                let ((), allocations) = allocations_during(|| {
                    let (mut prefill, decode) = placement.sides();
                    let mut decode = decode.expect("a pair's decode side");
                    prefill.sent();
                    decode.sent();
                    report(&prefill, empty);
                    report(&decode, empty);
                });
                allocations
            };
            for _ in 0..16 {
                serve();
            }
            (0..256).map(|_| serve()).sum()
        };
        for (takes, a_side) in [(no_end, 0), (EventSet::LEASE, 1)] {
            let empty = a_side == 0;
            let told = Arc::new(Told::default());
            let document = PolicySpec::preset("round_robin").expect("a preset of this build");
            let engine = engine_under(document, "round_robin", Some((&told, takes)));
            let list: Arc<[Arc<dyn Worker>]> = (0..8)
                .map(|at| ready_worker(&format!("http://w{at}:8000"), MODEL))
                .collect();
            let cell = ListCell::default();
            let lent = LentList::of(&list, &cell);
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            let serve = || {
                let placement = engine.place(&request).expect("a worker of the list");
                assert!(placement.owes_events(), "a stage takes its dispatch");
                let placement = placement.kept();
                let ((), allocations) = allocations_during(|| {
                    let (mut side, none) = placement.sides();
                    assert!(none.is_none());
                    side.sent();
                    report(&side, empty);
                });
                allocations
            };
            for _ in 0..16 {
                serve();
            }
            let before = told.read();
            let allocations: usize = (0..256).map(|_| serve()).sum();
            assert_eq!(allocations, 256 * a_side, "a single request's side");
            let after = told.read();
            let since = [0, 1, 2, 3].map(|word| after[word] - before[word]);
            let each = 256 * a_side;
            assert_eq!(since, [each, 256, each, 0], "the words the stage takes");

            let told = Arc::new(Told::default());
            let document = PolicySpec::pair_presets("round_robin", "round_robin");
            let document = document.expect("the pair presets");
            let engine = engine_under(document, "decode", Some((&told, takes)));
            let allocations = pairs(engine, empty);
            assert_eq!(allocations, 256 * (1 + 2 * a_side), "a pair's two sides");
        }
        let document = PolicySpec::pair_presets("round_robin", "round_robin");
        let engine = engine_under(document.expect("the pair presets"), "decode", None);
        assert_eq!(pairs(engine, true), 0, "a pair that holds no lease");
    }

    #[test]
    fn an_all_vetoed_load_limit_decision_allocates_nothing_for_fallback_tracing() {
        use std::cell::Cell;

        use serde_json::json;
        use smg_grand_central::{document::Admission, engine::LiftedVeto};
        use smg_worker::runtime::PoolRoutingSummary;

        let mut document = PolicySpec::preset("round_robin").expect("preset");
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let run = |model: &str, vetoed: bool| {
            let list: Arc<[Arc<dyn Worker>]> = Arc::from(
                (0..16)
                    .map(|i| {
                        let w = ready_worker(&format!("http://{model}-w{i}:8000"), model);
                        if vetoed {
                            assert!(w.set_overloaded(true));
                        }
                        w
                    })
                    .collect::<Vec<_>>(),
            );
            let cell = ListCell::with_summary(PoolRoutingSummary::from_workers(&list));
            let lifted = Cell::new(LiftedVeto::None);
            let mut req = PlaceRequest::of(model, WorkerLists::Single(LentList::of(&list, &cell)));
            req.priority = 200;
            req.lifted_veto_kept = Some(&lifted);
            drop(engine.place(&req).expect("warmup places"));
            lifted.set(LiftedVeto::None);
            let (placed, allocs) = allocations_during(|| engine.place(&req));
            drop(placed.expect("steady decision places"));
            (allocs, req.lifted_veto())
        };

        let (unvetoed_allocs, unvetoed_lifted) = run("alloc-unvetoed", false);
        assert_eq!(unvetoed_lifted, LiftedVeto::None);
        let (vetoed_allocs, vetoed_lifted) = run("alloc-vetoed", true);
        assert_eq!(vetoed_lifted, LiftedVeto::Overload);
        assert_eq!(
            vetoed_allocs, unvetoed_allocs,
            "all-vetoed fallback tracing must not allocate beyond the unvetoed path"
        );
    }

    #[test]
    fn a_steady_ticket_give_up_allocates_nothing_across_room_tiers() {
        use serde_json::json;
        use smg_grand_central::{document::Admission, engine::Unplaced};

        let mut document = PolicySpec::preset("round_robin").expect("preset");
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        }))
        .expect("admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

        let mut pools = Vec::new();
        for target in [1usize, 4, 12] {
            while pools.len() < target {
                let idx = pools.len();
                let model = format!("alloc-room-{idx}");
                let list: Arc<[Arc<dyn Worker>]> =
                    Arc::from([ready_worker(&format!("http://alloc-w{idx}:8000"), &model)]);
                pools.push((model, list, ListCell::default()));
            }
            for (model, list, cell) in &pools {
                let mut req =
                    PlaceRequest::of(model, WorkerLists::Single(LentList::of(list, cell)));
                req.priority = -100;
                let filled = engine.place(&req).expect("first fills limit");
                for round in 0..4 {
                    let ticket = match engine.place(&req) {
                        Err(Unplaced::Held(t)) => t,
                        other => panic!("expected held ticket for {model}, got {other:?}"),
                    };
                    let ((), allocations) = allocations_during(|| {
                        engine.give_up(ticket, ReleaseReason::Abandoned);
                    });
                    if round > 0 {
                        assert_eq!(
                            allocations, 0,
                            "steady give_up for {model} with {target} rooms allocated"
                        );
                    }
                }
                drop(filled);
            }
        }
    }

    #[test]
    fn a_preemptible_list_as_non_pruning_and_steady_prune_allocate_nothing_extra() {
        use serde_json::json;
        use smg_grand_central::document::Admission;

        let mut document = PolicySpec::preset("round_robin").expect("preset");
        let admission: Admission = serde_json::from_value(json!({
            "load_limits": { "single": [{ "limit": 256, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [
                    { "priority": 0, "size": 8, "timeout_ms": 1000, "can_preempt": true },
                    { "priority": -1, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
                ],
            },
        }))
        .expect("admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
        let catalog = StageRegistry::builtin().holding_requests();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let list = ready_list(1);
        let cell = ListCell::default();
        let place_one = || {
            let mut req = PlaceRequest::of(MODEL, WorkerLists::Single(LentList::of(&list, &cell)));
            req.priority = -100;
            let (placed, wait) = engine.preemptible(|| engine.place(&req));
            (placed.expect("placed"), wait.expect("listed"))
        };

        // Warm all 16 shards of Bookings, Listings, and List so every shard has cap >= 4.
        for _ in 0..4 {
            let mut warm = Vec::with_capacity(128);
            for _ in 0..128 {
                warm.push(place_one());
            }
            drop(warm);
            for _ in 0..16 {
                drop(place_one());
            }
        }

        // Measure non-pruning placement allocations with only 1 live entry on shard 0
        // (total simultaneous bookings <= 2, below every shard's min non-empty map capacity).
        let anchor = place_one();
        for _ in 0..15 {
            drop(place_one());
        }
        let (probe, baseline) = allocations_during(place_one);
        assert!(baseline > 0);
        drop((probe, anchor));

        // Steady single-entry prune (each shard holds 1 ended entry, matching eviction steady state).
        for _ in 0..16 {
            drop(place_one());
        }
        for _ in 0..16 {
            let (pair, allocs) = allocations_during(place_one);
            assert_eq!(
                allocs, baseline,
                "single-entry list_as prune must add zero heap allocations"
            );
            drop(pair);
        }

        // Steady multi-entry prune (4 ended entries per shard): warm staging buffer once per shard.
        for round in 0..2 {
            let mut wave = Vec::with_capacity(64);
            for _ in 0..64 {
                wave.push(place_one());
            }
            drop(wave);
            for _ in 0..16 {
                let (pair, allocs) = allocations_during(place_one);
                if round == 1 {
                    assert_eq!(
                        allocs, baseline,
                        "steady multi-entry list_as prune must add zero heap allocations"
                    );
                }
                drop(pair);
            }
        }
    }
}

#[cfg(feature = "worker-host")]
mod status_tells {
    use std::sync::Arc;

    use smg_grand_central::{
        service::replication::Log,
        store::{MemoryStore, Registrant, WorkerFacts, WorkerStatus},
        worker_host::{Members, Objects},
    };
    use smg_worker::registry::WorkerRegistry;

    use super::allocations_during;

    fn a_connect_signal(journaled: bool, models: usize) -> usize {
        a_connect_signal_behind(journaled, models, 0)
    }

    /// [`a_connect_signal`] of a worker laid ahead of `joins` workers, each of a model of its
    /// own: a membership write that none of the worker's models sees, and the fleet does.
    fn a_connect_signal_behind(journaled: bool, models: usize, joins: usize) -> usize {
        let store = if journaled {
            MemoryStore::journaled(Arc::new(Log::new(64)))
        } else {
            MemoryStore::new()
        };
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let lay = |key: String, models: Vec<String>| {
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models,
                dp_size: 1,
                ..WorkerFacts::default()
            };
            let laid = objects.upsert(&store, facts, Registrant::Control);
            laid.expect("a registration").id()
        };
        let one = |turn: usize| {
            let named = (0..models).map(|at| format!("m{at}")).collect();
            let id = lay(format!("http://w{turn}:8000"), named);
            for join in 0..joins {
                let alone = format!("http://w{turn}-{join}:8000");
                lay(alone.clone(), vec![alone]);
            }
            let row = objects.read_row(id).expect("the row");
            let signal = || objects.connect_row(&store, id, row.revision);
            let ((), allocations) = allocations_during(signal);
            let cut = objects.checkpoint(&store).rows;
            let stands = cut.iter().find(|row| row.id == id).map(|row| row.status);
            assert_eq!(
                stands,
                Some(WorkerStatus::Ready),
                "the signal readied the row"
            );
            allocations
        };
        (0..8).map(one).min().expect("eight rows")
    }

    /// The keeper builds a model ID list only for a journal entry. Neither the store nor
    /// the log copies the IDs again. Three models: with the fleet's, four routing summaries,
    /// which fill a worker state's inline slots (the case below).
    #[test]
    fn a_status_tell_copies_its_models_once_and_for_a_journal_alone() {
        const MODELS: usize = 3;
        for journaled in [false, true] {
            let one = a_connect_signal(journaled, 1);
            let many = a_connect_signal(journaled, MODELS);
            let more = if journaled { MODELS - 1 } else { 0 };
            assert_eq!(
                many,
                one + more,
                "a journal {journaled}: {one} for one model, {many} for {MODELS}"
            );
        }
    }

    /// A worker has one routing summary per model plus the fleet's; a state move allocates once
    /// when any live summary sits past the four inline slots. A write attaches each new summary
    /// before its old one drops, and the state move puts it into the slot that frees. So writes
    /// add nothing to what a 3-model worker allocates (4+ models always allocate).
    #[cfg(feature = "in-process")]
    #[test]
    fn a_status_tell_lists_the_summaries_past_its_states_four_slots() {
        let tell = |models, joins| a_connect_signal_behind(false, models, joins);
        let (three, four) = (tell(3, 0), tell(4, 0));
        assert_eq!(four, three + 1, "four models and the fleet: five summaries");
        for joins in 1..=3 {
            assert_eq!(tell(3, joins), three, "behind {joins} writes of the fleet");
        }
    }
}

#[cfg(feature = "worker-host")]
mod row_reads {
    use std::sync::Arc;

    use smg_grand_central::{
        store::{MemoryStore, Registrant, WorkerFacts},
        worker_host::{Members, Objects},
    };
    use smg_worker::{model_card::ModelCard, registry::WorkerRegistry};

    use super::allocations_during;

    fn a_row_read(filled: bool) -> usize {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let key = "http://w:8000".to_owned();
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            models: vec!["m0".to_owned(), "m1".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        let laid = objects.upsert(&store, facts, Registrant::Control);
        let id = laid.expect("a registration").id();
        if filled {
            let object = objects.object(id).expect("the row's object");
            let worker = objects.registry().get(&object).expect("the object");
            let card = |model: &str| {
                ModelCard::new(model)
                    .with_display_name("M")
                    .with_aliases(["m-a", "m-b"])
                    .with_hf_model_type("llama")
                    .with_architectures(vec!["LlamaForCausalLM".to_owned()])
                    .with_tokenizer_path(model)
                    .with_chat_template("x".repeat(4096))
                    .with_reasoning_parser("r")
                    .with_tool_parser("t")
            };
            let cards = vec![card("m0"), card("m1")];
            let changed = objects.registry().refresh_models(&worker, cards);
            assert!(changed, "the object took the filled cards");
        }
        let one = |_| {
            let (row, allocations) = allocations_during(|| objects.read_row(id));
            assert_eq!(row.expect("the row").facts.models, ["m0", "m1"]);
            allocations
        };
        (0..4).map(one).min().expect("four reads")
    }

    #[test]
    fn a_row_read_copies_a_models_id_and_no_card() {
        let (built, filled) = (a_row_read(false), a_row_read(true));
        assert_eq!(filled, built, "ids alone against filled cards");
    }
}

#[cfg(all(feature = "in-process", feature = "worker-host"))]
mod pair_derivations {
    use std::sync::Arc;

    use smg_grand_central::{
        document::Pairing,
        engine::Role,
        store::{MemoryStore, Registrant, WorkerFacts},
        worker_host::{Members, Objects},
    };
    use smg_worker::registry::WorkerRegistry;

    use super::allocations_during;

    fn two_asks(transport: Option<&str>, contract: Option<&str>) -> [usize; 2] {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        for (name, role) in [("p", Role::Prefill), ("d", Role::Decode)] {
            let key = format!("http://{name}:8000");
            let label = |name: &str, value: &str| (name.to_owned(), value.to_owned());
            let transport = transport.map(|name| label("disaggregation_transfer_backend", name));
            let contract = contract.map(|contract| label("sglang_prepared_key", contract));
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role,
                engine_kind: "sglang".to_owned(),
                models: vec!["m".to_owned()],
                dp_size: 1,
                labels: transport.into_iter().chain(contract).collect(),
                ..WorkerFacts::default()
            };
            let laid = objects.upsert(&store, facts, Registrant::Control);
            laid.expect("a registration");
        }
        let registry = objects.registry();
        let generation = registry
            .model_generation("m")
            .expect("the model's generation");
        let ask = || {
            objects
                .pair_classes(&generation, Pairing::Lenient)
                .pairs(0, 0)
        };
        [(); 2].map(|()| {
            let (pairs, allocations) = allocations_during(ask);
            assert!(pairs, "one contract on both sides, or none");
            allocations
        })
    }

    #[test]
    fn a_first_ask_for_the_pair_classes_copies_each_contract_once() {
        let [bare, again] = two_asks(Some("nixl"), None);
        let [stating, later] = two_asks(Some("nixl"), Some("c1"));
        assert_eq!(stating, bare + 2, "a contract beside a transport");
        let [silent, quiet] = two_asks(None, None);
        let [alone, still] = two_asks(None, Some("c1"));
        assert_eq!(alone, silent + 4, "a contract alone");
        let behind = [again, later, quiet, still];
        assert_eq!(behind, [0; 4], "an ask behind the first");
    }
}

#[test]
fn has_capacity_limits_decision_after_the_first_allocates_nothing() {
    let build = |refuse: bool| {
        let doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "limited": {
                    "filter": [
                        "healthy",
                        {
                            "has-capacity": {
                                "limits": [
                                    {
                                        "limit": 1000,
                                        "headroom_percent": 10,
                                        "metrics": [
                                            { "name": "candidate.in_flight", "multiplier": 10 },
                                            { "name": "load.running", "multiplier": 50 },
                                            { "name": "request.prompt_tokens" },
                                            { "name": "request.max_output_tokens" }
                                        ]
                                    }
                                ],
                                "refuse_when_all_overloaded": refuse
                            }
                        }
                    ],
                    "score": ["least-requests"],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "limited" }]
        }))
        .expect("has-capacity.limits spec parses");
        doc.validate().expect("has-capacity.limits spec validates")
    };
    let steer = build(false);
    let shed = build(true);
    let n = 512u32;
    let view = fleet(n);
    let pool = pool(n);
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let mut req = facts(1);
    req.prompt_tokens = 100;
    req.max_output_tokens = 50;
    assert!(steer
        .decide(&req, &pool, &view, &cx, &mut scratch)
        .pick()
        .is_some());
    let (decision, allocations) =
        allocations_during(|| steer.decide(&req, &pool, &view, &cx, &mut scratch));
    assert!(decision.pick().is_some());
    assert_eq!(allocations, 0, "has-capacity.limits normal pick allocated");

    let mut over = facts(2);
    over.prompt_tokens = 2000;
    assert!(steer
        .decide(&over, &pool, &view, &cx, &mut scratch)
        .pick()
        .is_some());
    let (steered, allocations) =
        allocations_during(|| steer.decide(&over, &pool, &view, &cx, &mut scratch));
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    assert_eq!(
        allocations, 0,
        "has-capacity.limits steer fallback allocated"
    );

    assert!(shed
        .decide(&over, &pool, &view, &cx, &mut scratch)
        .pick()
        .is_none());
    let (refused, allocations) =
        allocations_during(|| shed.decide(&over, &pool, &view, &cx, &mut scratch));
    assert!(refused.pick().is_none());
    assert_eq!(allocations, 0, "has-capacity.limits shed allocated");
}

#[test]
fn a_session_affinity_decision_after_the_first_allocates_nothing() {
    let doc: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "weighted": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "sessions": { "sticky": {} },
        "bindings": [
            {
                "match": { "model": "*", "header": { "name": "x-pin", "values": ["1"] } },
                "profile": "pin",
                "sessions": "sticky"
            },
            { "match": { "model": "*" }, "profile": "weighted" }
        ]
    }))
    .expect("session-affinity spec parses");
    let engine = doc.validate().expect("session-affinity spec validates");
    let n = 512u32;
    let view = fleet(n);
    let pool = pool(n);
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let mut pin_header = smg_grand_central::engine::Header::default();
    pin_header.name = 0;
    pin_header.value = "1";
    let pin_headers = [pin_header];
    let places = [1u32];
    let mut pin_cx = Constraints::default();
    pin_cx.places = Some(&places);
    let mut pin_facts = facts(1);
    pin_facts.headers = &pin_headers;
    pin_facts.session_key = Identity::plain("talk-1");
    let pin_decision = engine.decide(&pin_facts, &pool, &view, &pin_cx, &mut scratch);
    let pin_pick = pin_decision.pick().expect("pin pick");
    let target = *pin_pick.targets.first().expect("pin target");
    let mut lease = Lease::default();
    lease.session = pin_facts.session();
    lease.session_verdict = pin_pick.session_verdict;
    lease.issued_micros = pin_facts.now_micros;
    engine.on_dispatched(&lease, &target, Side::Single, 0);

    let mut keyed = facts(2);
    keyed.session_key = Identity::plain("talk-1");
    assert!(engine
        .decide(&keyed, &pool, &view, &cx, &mut scratch)
        .pick()
        .is_some());
    let mut next = facts(3);
    next.session_key = Identity::plain("talk-1");
    let (decision, allocations) =
        allocations_during(|| engine.decide(&next, &pool, &view, &cx, &mut scratch));
    assert_eq!(
        decision
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(1)
    );
    assert_eq!(allocations, 0, "a session-affinity decision allocated");
}

#[cfg(feature = "in-process")]
#[tokio::test]
async fn placeholder_has_room_after_the_first_decision_allocates_nothing() {
    let has_room = serde_json::json!({
        "filter": [
            "healthy",
            {
                "has-room": {
                    "used": {
                        "load.waiting_uncached_tokens": 1.0,
                        "sent.tokens": 1.0
                    },
                    "capacity_per_worker": 5_000.0
                }
            }
        ],
        "score": ["least-requests"],
        "pick": "best"
    });
    estimated_worker_is_picked_without_allocating(has_room, 0);
}

/// The estimated worker owes 4,000 tokens, or 8,000 where its send counts twice; its peer 6,000.
#[cfg(feature = "in-process")]
#[tokio::test]
async fn placeholder_least_load_after_the_first_decision_allocates_nothing() {
    for pick in ["best", "power-of-two"] {
        let least_load = serde_json::json!({ "score": ["least-load"], "pick": pick });
        estimated_worker_is_picked_without_allocating(least_load, 6_000);
    }
}

/// One worker estimates 4,000 waiting tokens 5 ms behind a send of 4,000, and its peer reports two
/// requests and `peer_waiting` tokens.
#[cfg(feature = "in-process")]
fn estimated_worker_is_picked_without_allocating(profile: serde_json::Value, peer_waiting: u32) {
    use std::sync::Arc;

    use smg_grand_central::engine::{
        decide as decide_pool, worker_id, DecisionClock, Live, PoolRecords,
    };
    use smg_worker::{
        common_proto::EngineLoad,
        identity::basic::Worker,
        test_support::{BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{ConnectionMode, RuntimeType, WorkerStatus},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let make = |url: &str| {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register");
        w
    };
    let a = make("grpc://alloc-estimate-a.invalid:50051");
    let b = make("grpc://alloc-estimate-b.invalid:50051");
    b.increment_load();
    b.increment_load();
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_send = t0 + Duration::from_millis(95);
    let t_ph = t0 + Duration::from_millis(100);
    let t_after = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let estimate = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        dp_rank_mask: Some(0b1),
        ..EngineLoad::default()
    };
    let idle = EngineLoad {
        dp_rank_count: Some(1),
        waiting_requests: if peer_waiting == 0 { 0 } else { 2 },
        waiting_uncached_tokens: Some(peer_waiting),
        ..EngineLoad::default()
    };
    monitor.apply_pushed_load(&a, 0, &estimate, t_ph);
    monitor.apply_pushed_load(&b, 0, &idle, t_ph);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let doc: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": profile },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("parse");
    let spec = AppliedSpec::validate(&doc).expect("valid");
    let records = PoolRecords::new(&workers, &spec, &clock);
    let mut lease = Lease::default();
    lease.issued_micros = clock.micros(t_send);
    lease.tokens = 4_000;
    let mut target = Target::default();
    target.id = worker_id(a.as_ref());
    spec.engine()
        .on_dispatched(&lease, &target, Side::Single, 0);
    a.increment_load();

    let cx = Constraints::default();
    let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let mut warm = RequestFacts::default();
    let first = decide_pool(spec.engine(), &records, &workers, &live, &mut warm, &cx);
    assert_eq!(
        first
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );

    let mut run = RequestFacts::default();
    let (dec, allocs) =
        allocations_during(|| decide_pool(spec.engine(), &records, &workers, &live, &mut run, &cx));
    assert_eq!(
        dec.pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );
    assert_eq!(allocs, 0, "an estimate over covered sends allocated");

    lease.issued_micros = clock.micros(t_after);
    lease.tokens = 500;
    spec.engine()
        .on_dispatched(&lease, &target, Side::Single, 0);
    let mut run_scan = RequestFacts::default();
    let (dec_scan, allocs_scan) = allocations_during(|| {
        decide_pool(spec.engine(), &records, &workers, &live, &mut run_scan, &cx)
    });
    assert_eq!(
        dec_scan
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );
    assert_eq!(allocs_scan, 0, "an estimate behind a later send allocated");
}
