//! Counts cover only the deciding thread. `Beside` makes a process-wide count fail even with an
//! idle harness.

mod common;

use std::{
    hint::black_box,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use common::counting_alloc::{calls, Counting};
use smg_grand_central::{
    document::PolicySpec,
    engine::{
        Candidate, Constraints, EncodeItems, EncodePlaced, EncodePool, EncoderFacts, Identity,
        PairPools, Phase, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    policies::consistent_hashing::LentRing,
    store::EncodeHandoff,
};

#[global_allocator]
static GLOBAL: Counting = Counting(std::alloc::System);

fn encoders(n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(1_000 + u64::from(i));
            row.key = 1_000 + i;
            row.role = Role::Encode;
            row.health.healthy = true;
            row.ec_compatible = true;
            row.vision = true;
            row
        })
        .collect()
}

struct Beside {
    stop: Arc<AtomicBool>,
    made: Arc<AtomicUsize>,
    allocating: Option<thread::JoinHandle<()>>,
}

impl Beside {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let made = Arc::new(AtomicUsize::new(0));
        let allocating = {
            let (stop, made) = (Arc::clone(&stop), Arc::clone(&made));
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    drop(black_box(Box::new([0u8; 64])));
                    made.fetch_add(1, Ordering::Release);
                }
            })
        };
        Self {
            stop,
            made,
            allocating: Some(allocating),
        }
    }

    /// Read `calls` first. Each release follows an allocation, so waiting for two increments
    /// with acquire loads puts the intervening allocation inside the measured window.
    fn allocations_of(&self, run: impl FnOnce()) -> usize {
        let before = calls();
        let beside_before = self.made.load(Ordering::Acquire);
        run();
        let waiting = Instant::now();
        while self.made.load(Ordering::Acquire) < beside_before + 2 {
            assert!(
                waiting.elapsed() < Duration::from_secs(10),
                "the second thread made no allocation in 10 s"
            );
            thread::yield_now();
        }
        calls() - before
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let ended = self.allocating.take().map(thread::JoinHandle::join);
        // A case that is failing already keeps its own failure.
        if !thread::panicking() {
            assert!(
                matches!(ended, Some(Ok(()))),
                "the allocating thread ended by a panic"
            );
        }
    }
}

#[test]
fn an_encode_items_decision_allocates_nothing_after_the_first() {
    let beside = Beside::start();
    for preset in ["consistent_hashing", "least_load", "round_robin"] {
        let engine = PolicySpec::epd_presets(preset, "round_robin", "round_robin")
            .expect("an epd spec")
            .validate()
            .expect("validates");
        for n in [8u32, 64, 512] {
            let pool = encoders(n);
            let facts_of = |key: u64| {
                let mut facts = RequestFacts::default();
                facts.model = "m";
                facts.phase = Phase::Encode;
                facts.session_key = Identity::hashed(key);
                facts.seed = key;
                facts.now_micros = 1_000_000;
                facts
            };
            let mut pool_facts = PoolFacts::default();
            pool_facts.pool_size = n;
            pool_facts.generation = 1;
            let cx = Constraints::default();
            let mut scratch = Scratch::new();
            engine
                .decide(&facts_of(1), &pool_facts, &pool, &cx, &mut scratch)
                .pick()
                .expect("a pick");
            let mut picked = 0usize;
            let allocated = beside.allocations_of(|| {
                for key in 2..=200u64 {
                    let decision =
                        engine.decide(&facts_of(key), &pool_facts, &pool, &cx, &mut scratch);
                    picked += decision.pick().map_or(0, |p| p.targets.len());
                }
            });
            assert!(picked > 0);
            assert_eq!(
                allocated, 0,
                "{preset} over {n} encoders: {allocated} allocations in 199 decisions"
            );
        }
    }
}

fn side(role: Role, first: u32, n: u32) -> Vec<Candidate> {
    (0..n)
        .map(|i| {
            let mut row = Candidate::default();
            row.position = i;
            row.id = WorkerId(u64::from(first + i));
            row.key = first + i;
            row.role = role;
            row.health.healthy = true;
            row.pair_class = 1;
            row.has_capacity = true;
            row.has_room = true;
            row.vision = true;
            row
        })
        .collect()
}

#[derive(Debug)]
struct ByRow(Vec<WorkerId>);

impl LentRing for ByRow {
    fn position(&self, key: &str) -> u64 {
        u64::from(key.as_bytes().first().copied().unwrap_or(0))
    }

    fn walk(&self, _: u64, _: &mut dyn FnMut(&str) -> bool) {}

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        let (before, behind) = self.0.split_at(position as usize % self.0.len().max(1));
        let _ = behind.iter().chain(before).any(|&id| take(id));
    }
}

const TEXTS: [&str; 8] = ["a0", "b1", "c2", "d3", "e4", "f5", "g6", "h7"];

#[test]
fn an_encode_pair_decision_allocates_nothing_after_its_first_32() {
    let beside = Beside::start();
    let (push, prepared) = (EncodeHandoff::Push, EncodeHandoff::PreparedInput);
    for (preset, unfiltered, lent, handoff) in [
        ("consistent_hashing", false, false, push),
        ("consistent_hashing", false, true, push),
        ("consistent_hashing", false, true, prepared),
        ("least_load", false, false, push),
        ("round_robin", false, false, push),
        ("round_robin", true, false, push),
    ] {
        let mut spec =
            PolicySpec::epd_presets(preset, "round_robin", "round_robin").expect("an epd spec");
        if unfiltered {
            let encode = spec.profiles.get_mut("encode").expect("the encode profile");
            encode.filter.retain(|entry| entry.name() != "healthy");
        }
        let engine = spec.validate().expect("validates");
        for n in [8u32, 64, 512] {
            for left_out in [false, true] {
                let prefills = side(Role::Prefill, 10_000, n);
                let mut decodes = side(Role::Decode, 20_000, n);
                let mut pool = side(Role::Encode, 30_000, n);
                if left_out {
                    for row in decodes.iter_mut().skip(1).step_by(2) {
                        row.vision = false;
                    }
                    for row in pool.iter_mut().skip(1).step_by(2) {
                        row.health.healthy = false;
                    }
                }
                let of_encoders: Vec<EncoderFacts> = (0..n)
                    .map(|i| {
                        let mut encoder = EncoderFacts::default();
                        encoder.class = 1 + i % 2;
                        encoder.handoff = handoff;
                        encoder.references = false;
                        encoder
                    })
                    .collect();
                let prefill_classes: Vec<u32> = (0..n).map(|i| 1 + i % 2).collect();
                let mut pools = PairPools::default();
                pools.prefills = &prefills;
                pools.decodes = &decodes;
                let mut encode = EncodePool::default();
                encode.encoders = &pool;
                encode.facts = &of_encoders;
                encode.prefill_classes = &prefill_classes;
                encode.affinity = &[];
                let mut pool_facts = PoolFacts::default();
                pool_facts.pool_size = n;
                pool_facts.generation = 1;
                let cx = Constraints::default();
                let stalled = [0u32];
                let mut masked = Constraints::default();
                masked.stalled = &stalled;
                let mut scratch = Scratch::new();
                let mut placed = EncodePlaced::new();
                let ring = ByRow(pool.iter().map(|row| row.id).collect());
                let mut decide = |seed: u64, cx: &Constraints<'_>| {
                    let keys = [1u64, 2, 3].map(|item| {
                        if lent {
                            Identity::plain(TEXTS[(seed + item) as usize % TEXTS.len()])
                        } else {
                            Identity::hashed(seed * 16 + item)
                        }
                    });
                    let mut facts = RequestFacts::default();
                    facts.model = "m";
                    facts.media.images = 1;
                    facts.seed = seed;
                    facts.now_micros = 1_000_000;
                    let mut items = EncodeItems::default();
                    items.keys = &keys;
                    items.one = None;
                    items.references = false;
                    items.decode_images = left_out;
                    items.ring = lent.then_some(&ring as &dyn LentRing);
                    let decision = engine.decide_encode_pair(
                        &facts,
                        &pool_facts,
                        pools,
                        encode,
                        items,
                        cx,
                        cx,
                        cx,
                        &mut scratch,
                        &mut placed,
                    );
                    decision.pick().expect("a pick");
                    placed.encoders().len()
                };
                for seed in 1..=32u64 {
                    assert_eq!(decide(seed, &cx), 3);
                }
                let mut encoders_placed = 0usize;
                let allocated = beside.allocations_of(|| {
                    for seed in 33..=231u64 {
                        let cx = if seed < 132 { &cx } else { &masked };
                        encoders_placed += decide(seed, cx);
                    }
                });
                assert_eq!(encoders_placed, 3 * 199);
                assert_eq!(
                    allocated, 0,
                    "{preset} over {n} of each side, rows left out: {left_out}, no hard filter on the mask: {unfiltered}, a ring lent for the items: {lent}, the handoff {handoff:?}: {allocated} allocations in 199 decisions"
                );
            }
        }
    }
}

#[test]
fn an_encode_pair_decision_allocates_nothing_with_an_unrelated_retirement_active() {
    use smg_grand_central::{stages::Lifecycle as _, tracking::Membership};

    let beside = Beside::start();
    let engine = PolicySpec::epd_presets(
        "consistent_hashing",
        "consistent_hashing",
        "consistent_hashing",
    )
    .expect("epd consistent_hashing presets")
    .validate()
    .expect("validates");
    engine.on_membership(&Membership::Removed(WorkerId(999_999)));

    let n = 8u32;
    let prefills = side(Role::Prefill, 10_000, n);
    let decodes = side(Role::Decode, 20_000, n);
    let pool = side(Role::Encode, 30_000, n);
    let of_encoders: Vec<EncoderFacts> = (0..n)
        .map(|i| {
            let mut encoder = EncoderFacts::default();
            encoder.class = 1 + i % 2;
            encoder.handoff = EncodeHandoff::Push;
            encoder
        })
        .collect();
    let prefill_classes: Vec<u32> = (0..n).map(|i| 1 + i % 2).collect();
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    let mut encode = EncodePool::default();
    encode.encoders = &pool;
    encode.facts = &of_encoders;
    encode.prefill_classes = &prefill_classes;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = n;
    pool_facts.generation = 1;
    let cx = Constraints::default();
    let mut scratch = Scratch::new();
    let mut placed = EncodePlaced::new();

    let mut decide_epd = |seed: u64| {
        let keys = [Identity::hashed(seed * 16 + 1)];
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.media.images = 1;
        facts.seed = seed;
        facts.now_micros = 1_000_000;
        let mut items = EncodeItems::default();
        items.keys = &keys;
        let decision = engine.decide_encode_pair(
            &facts,
            &pool_facts,
            pools,
            encode,
            items,
            &cx,
            &cx,
            &cx,
            &mut scratch,
            &mut placed,
        );
        decision.pick().expect("epd pick");
    };
    for seed in 1..=32u64 {
        decide_epd(seed);
    }
    let allocated = beside.allocations_of(|| {
        for seed in 33..=132u64 {
            decide_epd(seed);
        }
    });
    assert_eq!(
        allocated, 0,
        "warmed EPD pass with an unrelated retirement active allocated {allocated} times"
    );

    // Also pin PD recovery (`vetoed::paired`) with an unrelated retirement active.
    let mut over_prefills = side(Role::Prefill, 10_000, n);
    for p in &mut over_prefills {
        p.health.overloaded = true;
    }
    let mut over_pools = PairPools::default();
    over_pools.prefills = &over_prefills;
    over_pools.decodes = &decodes;
    let mut decide_recovery = |seed: u64| {
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.seed = seed;
        facts.now_micros = 1_000_000;
        let decision = engine.decide_pair(&facts, &pool_facts, over_pools, &cx, &cx, &mut scratch);
        decision.pick().expect("overloaded pair recovery pick");
    };
    for seed in 1..=16u64 {
        decide_recovery(seed);
    }
    let allocated_recovery = beside.allocations_of(|| {
        for seed in 17..=116u64 {
            decide_recovery(seed);
        }
    });
    assert_eq!(
        allocated_recovery, 0,
        "warmed PD recovery with an unrelated retirement active allocated {allocated_recovery} times"
    );
}

#[test]
fn a_pair_with_distinct_fences_allocates_nothing_while_retired() {
    use smg_grand_central::{
        document::Needs,
        engine::{Binding, Engine, Plan, Profile, WeightedScorer},
        policies::consistent_hashing::ConsistentHash,
        stages::{Best, Healthy, Lifecycle as _},
        tracking::Membership,
    };

    let beside = Beside::start();
    // Two distinct ConsistentHash fences (as produced by a partial profile reload keeping prefill
    // while rebuilding decode).
    let mut prefill_profile = Profile::of("prefill".into(), Box::new(Best));
    prefill_profile.filters.push(Box::new(Healthy));
    prefill_profile
        .scorers
        .push(WeightedScorer::of(Box::new(ConsistentHash::new(None)), 1.0));
    let mut decode_profile = Profile::of("decode".into(), Box::new(Best));
    decode_profile.filters.push(Box::new(Healthy));
    decode_profile
        .scorers
        .push(WeightedScorer::of(Box::new(ConsistentHash::new(None)), 1.0));
    let mut binding = Binding::of("*".into(), 0);
    binding.plan = Plan::PdPair;
    binding.decode_profile = Some(1);
    let engine = Engine::new(
        vec![prefill_profile, decode_profile],
        vec![binding],
        1,
        Needs::default(),
    );
    engine.on_membership(&Membership::Removed(WorkerId(999_999)));

    let n = 8u32;
    let prefills = side(Role::Prefill, 10_000, n);
    let decodes = side(Role::Decode, 20_000, n);
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = n;
    pool_facts.generation = 1;
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let mut decide = |seed: u64| {
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.seed = seed;
        facts.now_micros = 1_000_000;
        engine
            .decide_pair(&facts, &pool_facts, pools, &cx, &cx, &mut scratch)
            .pick()
            .expect("distinct-fence PD pick");
    };
    for seed in 1..=16u64 {
        decide(seed);
    }
    let allocated = beside.allocations_of(|| {
        for seed in 17..=116u64 {
            decide(seed);
        }
    });
    assert_eq!(
        allocated, 0,
        "warmed PD pass with distinct active fences allocated {allocated} times"
    );

    // Also pin 3-way EPD with three distinct ConsistentHash fences (encode, prefill, decode).
    let mut encode_profile = Profile::of("encode".into(), Box::new(Best));
    encode_profile.filters.push(Box::new(Healthy));
    encode_profile
        .scorers
        .push(WeightedScorer::of(Box::new(ConsistentHash::new(None)), 1.0));
    let mut prefill_profile = Profile::of("prefill".into(), Box::new(Best));
    prefill_profile.filters.push(Box::new(Healthy));
    prefill_profile
        .scorers
        .push(WeightedScorer::of(Box::new(ConsistentHash::new(None)), 1.0));
    let mut decode_profile = Profile::of("decode".into(), Box::new(Best));
    decode_profile.filters.push(Box::new(Healthy));
    decode_profile
        .scorers
        .push(WeightedScorer::of(Box::new(ConsistentHash::new(None)), 1.0));
    let mut epd_binding = Binding::of("*".into(), 1);
    epd_binding.plan = Plan::Epd { encode: 0 };
    epd_binding.decode_profile = Some(2);
    let epd_engine = Engine::new(
        vec![encode_profile, prefill_profile, decode_profile],
        vec![epd_binding],
        1,
        Needs::default(),
    );
    epd_engine.on_membership(&Membership::Removed(WorkerId(999_999)));

    let enc_rows = side(Role::Encode, 30_000, n);
    let enc_facts: Vec<EncoderFacts> = (0..n)
        .map(|i| {
            let mut encoder = EncoderFacts::default();
            encoder.class = 1 + i % 2;
            encoder.handoff = EncodeHandoff::Push;
            encoder
        })
        .collect();
    let prefill_classes: Vec<u32> = (0..n).map(|i| 1 + i % 2).collect();
    let mut encode = EncodePool::default();
    encode.encoders = &enc_rows;
    encode.facts = &enc_facts;
    encode.prefill_classes = &prefill_classes;
    let mut placed = EncodePlaced::new();

    let mut decide_epd = |seed: u64| {
        let keys = [Identity::hashed(seed * 16 + 1)];
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.media.images = 1;
        facts.seed = seed;
        facts.now_micros = 1_000_000;
        let mut items = EncodeItems::default();
        items.keys = &keys;
        epd_engine
            .decide_encode_pair(
                &facts,
                &pool_facts,
                pools,
                encode,
                items,
                &cx,
                &cx,
                &cx,
                &mut scratch,
                &mut placed,
            )
            .pick()
            .expect("distinct-fence EPD pick");
    };
    for seed in 1..=32u64 {
        decide_epd(seed);
    }
    let allocated_epd = beside.allocations_of(|| {
        for seed in 33..=132u64 {
            decide_epd(seed);
        }
    });
    assert_eq!(
        allocated_epd, 0,
        "warmed EPD pass with three distinct active fences allocated {allocated_epd} times"
    );
}
