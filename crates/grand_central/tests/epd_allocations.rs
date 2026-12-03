//! The scratch rule, pinned on the `epd` plan: after the first decision on a
//! thread (which sizes the thread's scratch and lets the ring learn the pool),
//! an encode item's decision allocates nothing, over 8, 64 and 512 encoders
//! and under each encode preset; and neither does the plan's one decision
//! after its first 32, the pair with its items, with every row admitted or
//! with rows left out, and under a mask on every side that those first
//! decisions did not meet.
//! The count is the test thread's own
//! (`common::counting_alloc`), so what runs beside it in the process, the
//! harness included, is not charged to the decisions: a second thread
//! allocates inside every measured window.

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

/// A second thread that allocates until it is stopped, and how many
/// allocations it has made. That number moves after its allocation, so a
/// window is opened by the deciding thread's count first and stays open
/// until the number moved twice: the allocation between the two moves is
/// made inside the window, and a count that is not the deciding thread's
/// own reads it. Each move is released and each read acquires it. The
/// thread is stopped and joined where its owner ends, by a failed
/// assertion too.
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

    /// The deciding thread's allocations while `run` ran, in a window the
    /// second thread allocated in.
    fn allocations_of(&self, run: impl FnOnce()) -> usize {
        let before = calls();
        let beside_before = self.made.load(Ordering::Acquire);
        run();
        // The window closes only once the second thread allocated in it:
        // its number's second move follows an allocation made after the
        // first.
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
            // The first decision sizes the scratch and teaches the ring.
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

/// The rows of one side of a pair: ready, of pair class 1, every admission
/// bit set.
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

/// A caller's ring over the encode pool's rows, in their order: it names a
/// row by its id, and a key's place is the key's first byte. Nothing is
/// hashed and nothing is kept for a walk, so a decision that is lent it is
/// charged the engine's own work alone.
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

/// The texts an item's key carries where its request's caller lends a ring
/// for the items: each begins with a byte of its own.
const TEXTS: [&str; 8] = ["a0", "b1", "c2", "d3", "e4", "f5", "g6", "h7"];

/// The plan's one decision, the pair with three items, over two encode
/// classes that the prefills and the encoders take in turn. With rows left
/// out, the second class's encoders are not ready and every other decode
/// takes no image while the request asks one of its decode: the pair is
/// picked over its lists whole, with the admitted rows as each side's
/// places. The first decisions size the scratch, the sides' places and
/// the placed list, and let the ring learn
/// the encoders of both classes. They meet no mask: the measured decisions
/// meet one on every side from the hundredth on, and allocate nothing for
/// the list the encoders' is numbered anew into. Under one more engine
/// the encode profile holds no hard filter that reads the mask: the masked
/// encoder is
/// offered, and the mask is numbered with the encoders offered. Under one
/// more the items carry their text and the request's caller lends a ring
/// for them: the ring is asked a key's place and walked for each item, and
/// nothing is allocated for the place a key's run is stated. Under one
/// more the encoders take a prepared input: the three items are spread a
/// chunk an encoder, and nothing is allocated for the light encoders or
/// for the ones under the load bound.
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
                // The first row of each pool, masked.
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
