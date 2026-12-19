//! Refused rows behind a draw: the seed's stream past the draws' values, the
//! bound two draws share, and the rows a draw asks about.

use super::*;

#[test]
fn the_pass_behind_a_draw_reads_the_seeds_stream_past_the_draws_values() {
    // Four rows ready of sixty-four: `random` spends its bound on the
    // pick, and where all eight draws were refused the whole pass runs
    // on the stream past those eight values, never from its start.
    let pool = pool_of(64, |i| ![5, 20, 40, 60].contains(&i));
    let (engine, twin) = (preset("random"), preset("random"));
    let mut widened = 0;
    for seed in 0..200 {
        let facts = request(seed);
        let got = drawn(&engine, &facts, &pool);
        if got.trace().drew_first() {
            continue;
        }
        widened += 1;
        let mut stream = Draw::new(facts.seed);
        for _ in 0..DRAW_BOUND {
            stream.next_u64();
        }
        let past = RequestFacts {
            seed: stream.state(),
            ..facts
        };
        let want = whole_pass(&twin, &past, &pool);
        assert_eq!(positions(&got), positions(&want), "seed {seed}");
        assert_eq!(
            got.trace().seed,
            facts.seed,
            "the trace keeps the request's seed"
        );
    }
    assert!(widened > 50, "{widened} of 200 decisions widened");
}

#[test]
fn two_tied_rows_drawn_past_a_refused_one_are_ordered_on_the_stream_past_the_draws() {
    // Every second row ready and every ready row alike: the two rows
    // drawn tie, and the stream orders them from where the draws left
    // it, never from a value a draw already read.
    let pool: Vec<Candidate> = (0..64)
        .map(|i| Candidate {
            health: Health {
                healthy: i % 2 == 0,
                ..Health::default()
            },
            ..candidate(i, 0)
        })
        .collect();
    let engine = preset("power_of_two");
    let (mut past_a_refusal, mut second_first) = (0u32, 0u32);
    for seed in 0..400 {
        let facts = request(seed);
        let got = drawn(&engine, &facts, &pool);
        if !got.trace().drew_first() {
            continue;
        }
        // The two draws, replayed: each value of the stream is one row
        // asked, and the second draw passes over the first's row.
        let mut stream = Draw::new(facts.seed);
        let mut asked = 0u32;
        let mut draw_one = |except: Option<usize>| loop {
            let mut row = stream.below(pool.len() - usize::from(except.is_some()));
            if except.is_some_and(|taken| row >= taken) {
                row += 1;
            }
            asked += 1;
            if pool[row].health.healthy {
                break row;
            }
        };
        let first = draw_one(None);
        let second = draw_one(Some(first));
        if asked == 2 {
            continue;
        }
        past_a_refusal += 1;
        let past = RequestFacts {
            seed: stream.state(),
            ..facts
        };
        let kept = [first as u32, second as u32];
        let mut want = Targets::new();
        PowerOfTwo.pick(
            &past,
            &pool,
            &kept,
            &[0.5, 0.5],
            TieBand::NORMALIZED,
            &mut want,
        );
        let want: Vec<u32> = want.iter().map(|t| t.position).collect();
        assert_eq!(positions(&got), want, "seed {seed}");
        second_first += u32::from(want.first() == Some(&kept[1]));
    }
    assert!(
        second_first > 20 && past_a_refusal - second_first > 20,
        "{past_a_refusal} decisions drew past a refused row, {second_first} put the second first"
    );
}

#[test]
fn the_two_draws_of_one_decision_share_its_bound_of_refused_rows() {
    use std::sync::atomic::{AtomicU32, Ordering};

    static ASKS: AtomicU32 = AtomicU32::new(0);
    static PASSES: AtomicU32 = AtomicU32::new(0);
    /// Keeps the fourth row it is asked about and no other; a whole
    /// pass keeps the pool as it stands and is counted apart.
    #[derive(Debug)]
    struct FourthAsk;
    impl Filter for FourthAsk {
        fn name(&self) -> &'static str {
            "fourth-ask"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            ASKS.fetch_add(1, Ordering::Relaxed) + 1 == 4
        }

        fn retain(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            PASSES.fetch_add(1, Ordering::Relaxed);
        }
    }
    let engine = Engine::new(
        vec![Profile {
            name: "two".into(),
            filters: vec![Box::new(FourthAsk)],
            scorers: Vec::new(),
            picker: Box::new(PowerOfTwo),
        }],
        vec![single_binding()],
        1,
        Needs::default(),
    );
    let pool = pool_of(64, |_| false);
    let got = drawn(&engine, &request(1), &pool);
    // Three rows refused, the fourth kept, then the second draw's rows
    // refused until the DECISION's bound: one ask more than the bound,
    // not the bound again for the second draw, and the whole pass
    // decides.
    assert_eq!(ASKS.load(Ordering::Relaxed), DRAW_BOUND + 1);
    assert_eq!(PASSES.load(Ordering::Relaxed), 1);
    assert!(!got.trace().drew_first());
    assert!(got.pick().is_some());
}

#[test]
fn a_draw_asks_about_its_targets_and_its_bound_of_refused_rows_and_no_row_more() {
    use std::sync::atomic::{AtomicU32, Ordering};

    static ASKS: AtomicU32 = AtomicU32::new(0);
    /// The health filter's word, with each ask about one row counted;
    /// a whole pass is the health filter's own and is not counted.
    #[derive(Debug)]
    struct Counted;
    impl Filter for Counted {
        fn name(&self) -> &'static str {
            "counted"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn keep(&self, facts: &RequestFacts<'_>, c: &Candidate, cx: &Constraints<'_>) -> bool {
            ASKS.fetch_add(1, Ordering::Relaxed);
            Healthy.keep(facts, c, cx)
        }

        fn retain(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            cx: &Constraints<'_>,
            kept: &mut Vec<u32>,
        ) {
            Healthy.retain(facts, candidates, cx, kept);
        }
    }
    let pickers: [(&str, Box<dyn Picker>); 5] = [
        ("passthrough", Box::new(Passthrough)),
        ("random", Box::new(Random)),
        ("round-robin", Box::new(RoundRobin::new())),
        ("power-of-two", Box::new(PowerOfTwo)),
        ("power-of-two-count-first", Box::new(PowerOfTwoCountFirst)),
    ];
    for (name, picker) in pickers {
        let engine = Engine::new(
            vec![Profile {
                name: name.into(),
                filters: vec![Box::new(Counted)],
                scorers: Vec::new(),
                picker,
            }],
            vec![single_binding()],
            1,
            Needs::default(),
        );
        for (fleet, refused) in REFUSED.into_iter().enumerate() {
            let pool = pool_of(64, refused);
            for seed in 0..50 {
                ASKS.store(0, Ordering::Relaxed);
                let decision = drawn(&engine, &request(seed), &pool);
                let asks = ASKS.load(Ordering::Relaxed) as usize;
                // The first fleet is ready whole: a draw there asks
                // about the rows it hands out and about no other.
                let most = if fleet == 0 {
                    assert!(decision.trace().drew_first(), "{name}, seed {seed}");
                    MAX_TARGETS
                } else {
                    MAX_TARGETS + DRAW_BOUND as usize
                };
                assert!(
                    (1..=most).contains(&asks),
                    "{name}, fleet {fleet}, seed {seed}: {asks} asks"
                );
            }
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn draw_write_tracking_stays_bounded_by_written_rows_not_pool_size() {
    use crate::engine::view::Cap;

    let passthrough = preset("passthrough");
    let pool_facts = PoolFacts::default();
    let cx = Constraints::default();
    for size in [64u32, 512] {
        let fixed = pool_of(size, |i| i == 0);
        let facts = request(7);
        let drawn = passthrough
            .drawn_for(&facts, &pool_facts, fixed.len())
            .expect("passthrough draws");
        let mut rows = vec![Candidate::default(); fixed.len()];
        let mut scratch = Scratch::default();
        let mut writes = 0usize;
        let mut write = |src: &Candidate, dst: &mut Candidate| {
            writes += 1;
            *dst = *src;
        };
        let got = passthrough.decide_drawn::<false>(
            drawn,
            &facts,
            &pool_facts,
            &fixed,
            &mut rows,
            &mut write,
            &cx,
            &mut scratch,
        );
        assert!(got.trace().drew_first(), "size {size}");
        assert_eq!(writes, MAX_TARGETS + 1, "size {size}");
        assert!(
            scratch.single.before_soft.len() <= writes,
            "passthrough size {size}: tracked {} words for {writes} writes",
            scratch.single.before_soft.len()
        );
    }

    let mut cache_doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    cache_doc
        .profiles
        .get_mut("cache_aware")
        .expect("cache_aware profile")
        .pick = spec::PickStage::Best(spec::BestParams { sample: 2 }).into();
    let cache = cache_doc.validate().expect("valid spec");
    let holders = [holding(0, 4), holding(1, 4)];
    for size in [64u32, 512] {
        let fixed = pool_of(size, |_| false);
        let facts = RequestFacts {
            named: Some(AffinityRows {
                holders: &holders,
                cap: Cap::Filled,
                ..AffinityRows::default()
            }),
            ..request(7)
        };
        let drawn = cache
            .drawn_or_again(&facts, &pool_facts, fixed.len())
            .expect("cache_aware draws");
        let mut rows = vec![Candidate::default(); fixed.len()];
        let mut scratch = Scratch::default();
        let mut writes = 0usize;
        let mut write = |src: &Candidate, dst: &mut Candidate| {
            writes += 1;
            *dst = *src;
        };
        let got = cache.decide_drawn::<true>(
            drawn,
            &facts,
            &pool_facts,
            &fixed,
            &mut rows,
            &mut write,
            &cx,
            &mut scratch,
        );
        assert!(got.trace().drew_first(), "cache_aware size {size}");
        assert!(
            scratch.single.before_soft.len() <= writes,
            "cache_aware AGAIN size {size}: tracked {} words for {writes} writes",
            scratch.single.before_soft.len()
        );
    }
}
