use super::*;
use crate::{
    document::spec::{BestParams, PickStage},
    engine::view::Cap,
};

fn holder(row: u32, blocks: u32) -> AffinityHolder {
    AffinityHolder {
        row,
        overlap_blocks: blocks,
        predicted_blocks: 0,
    }
}

fn named(holders: &[AffinityHolder], cap: Cap) -> AffinityRows<'_> {
    AffinityRows {
        holders,
        warming: &[],
        thin: false,
        mean_in_flight: None,
        drawn_idle_peer: false,
        tree: None,
        cap,
        cut: false,
    }
}

fn sample_of_two() -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.pick = PickStage::Best(BestParams { sample: 2 }).into();
    applied_of(document)
}

#[test]
fn a_draw_that_made_no_decision_is_taken_up_by_the_next_ask() {
    let (spec, clock) = (sample_of_two(), DecisionClock::new());
    let engine = spec.engine();
    let cx = Constraints::default();
    let (full, behind) = ([holder(0, 4), holder(1, 4)], [holder(5, 2)]);
    for every in [false, true] {
        let workers = fleet(24);
        for (at, worker) in workers.iter().enumerate() {
            if every || at < 2 {
                worker.set_overloaded(true);
            }
        }
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(engine, &clock, Instant::now(), None, None);
        let unsaid = pool.facts(&live, false);
        let mut write = |fixed: &Candidate, row: &mut Candidate| {
            *row = *fixed;
            live.write::<false>(&workers[fixed.position as usize], row);
        };
        for seed in 0..32 {
            let mut facts = single();
            facts.now_micros = live.now_micros();
            facts.seed = seed;
            facts.named = Some(named(&full, Cap::Filled));
            let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
            let drawn = drawn.expect("a request that names rows is its draw's");
            let mut rows = vec![Candidate::default(); pool.len()];
            let mut scratch = Scratch::default();
            let first = engine.decide_drawn::<true>(
                drawn,
                &facts,
                &unsaid,
                pool.fixed(),
                &mut rows,
                &mut write,
                &cx,
                &mut scratch,
            );
            let case = (every, seed);
            assert_eq!(first.asks_again(), Some(true), "{case:?}");
            facts.named = Some(named(&behind, Cap::ReadPast));
            let second = engine.decide_drawn::<true>(
                drawn,
                &facts,
                &unsaid,
                pool.fixed(),
                &mut rows,
                &mut write,
                &cx,
                &mut scratch,
            );
            let mut rows = vec![Candidate::default(); pool.len()];
            facts.named = Some(named(&behind, Cap::Unsaid));
            let once = engine.decide_drawn::<false>(
                drawn,
                &facts,
                &unsaid,
                pool.fixed(),
                &mut rows,
                &mut write,
                &cx,
                &mut Scratch::default(),
            );
            assert!(once.asks_again().is_none(), "{case:?}: a decision");
            assert_eq!(second, once, "{case:?}");
        }
    }
}

#[test]
fn a_draw_that_kept_nobody_asks_the_filters_about_the_holders_named() {
    let (spec, clock) = (sample_of_two(), DecisionClock::new());
    let engine = spec.engine();
    let cx = Constraints::default();
    let full = [holder(0, 4), holder(1, 4)];
    let workers = fleet(24);
    for (at, worker) in workers.iter().enumerate() {
        if at != 1 {
            worker.set_overloaded(true);
        }
    }
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(engine, &clock, Instant::now(), None, None);
    let unsaid = pool.facts(&live, false);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        *row = *fixed;
        live.write::<false>(&workers[fixed.position as usize], row);
    };
    for seed in 0..32 {
        let mut facts = single();
        facts.now_micros = live.now_micros();
        facts.seed = seed;
        facts.named = Some(named(&full, Cap::Filled));
        let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
        let drawn = drawn.expect("a request that names rows is its draw's");
        let mut rows = vec![Candidate::default(); pool.len()];
        let first = engine.decide_drawn::<true>(
            drawn,
            &facts,
            &unsaid,
            pool.fixed(),
            &mut rows,
            &mut write,
            &cx,
            &mut Scratch::default(),
        );
        assert!(first.asks_again().is_none(), "seed {seed}: a decision");
        facts.named = Some(named(&full, Cap::Unsaid));
        let mut rows = vec![Candidate::default(); pool.len()];
        let plain = engine.decide_drawn::<false>(
            drawn,
            &facts,
            &unsaid,
            pool.fixed(),
            &mut rows,
            &mut write,
            &cx,
            &mut Scratch::default(),
        );
        assert_eq!(first, plain, "seed {seed}");
    }
}

#[test]
fn a_draw_is_taken_up_by_no_other_ask() {
    let (spec, clock) = (sample_of_two(), DecisionClock::new());
    let engine = spec.engine();
    let cx = Constraints::default();
    let workers = fleet(24);
    for worker in &workers[..2] {
        worker.set_overloaded(true);
    }
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(engine, &clock, Instant::now(), None, None);
    let unsaid = pool.facts(&live, false);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        *row = *fixed;
        live.write::<false>(&workers[fixed.position as usize], row);
    };
    let (full, behind) = ([holder(0, 4), holder(1, 4)], [holder(5, 2)]);
    let mut facts = single();
    facts.now_micros = live.now_micros();
    facts.named = Some(named(&full, Cap::Filled));
    let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
    let drawn = drawn.expect("a request that names rows is its draw's");
    let mut rows = vec![Candidate::default(); pool.len()];
    let mut ask = |again: bool, facts: &RequestFacts<'_>, scratch: &mut Scratch| {
        let (fixed, rows) = (pool.fixed(), &mut rows[..]);
        if again {
            engine
                .decide_drawn::<true>(drawn, facts, &unsaid, fixed, rows, &mut write, &cx, scratch)
        } else {
            engine
                .decide_drawn::<false>(drawn, facts, &unsaid, fixed, rows, &mut write, &cx, scratch)
        }
    };
    let mut scratch = Scratch::default();
    assert_eq!(ask(true, &facts, &mut scratch).asks_again(), Some(true));
    let mut other = facts;
    other.seed += 1;
    other.named = Some(named(&behind, Cap::ReadPast));
    let behind_another = ask(true, &other, &mut scratch);
    assert_eq!(behind_another, ask(true, &other, &mut Scratch::default()));
    let mut plain = facts;
    plain.named = Some(named(&behind, Cap::Unsaid));
    let alone = ask(true, &plain, &mut Scratch::default());
    let mut scratch = Scratch::default();
    assert_eq!(ask(true, &facts, &mut scratch).asks_again(), Some(true));
    other.named = Some(named(&behind, Cap::Unsaid));
    let between = ask(false, &other, &mut scratch);
    assert_ne!(between, alone, "the two seeds draw apart");
    assert_eq!(ask(true, &plain, &mut scratch), alone);
    let mut again = facts;
    again.named = Some(named(&behind, Cap::ReadPast));
    assert_eq!(ask(true, &again, &mut scratch), alone, "no draw to take");
    assert_eq!(ask(true, &facts, &mut scratch).asks_again(), Some(true));
    let apart = fleet(16);
    let short = PoolRecords::new(&apart, &spec, &clock);
    let unsaid = short.facts(&live, false);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        *row = *fixed;
        live.write::<false>(&apart[fixed.position as usize], row);
    };
    let drawn = engine.drawn_for(&again, &unsaid, short.len());
    let drawn = drawn.expect("a request that names rows is its draw's");
    let mut over = |scratch: &mut Scratch| {
        let (fixed, mut rows) = (short.fixed(), vec![Candidate::default(); short.len()]);
        engine.decide_drawn::<true>(
            drawn, &again, &unsaid, fixed, &mut rows, &mut write, &cx, scratch,
        )
    };
    let fresh = over(&mut Scratch::default());
    assert_eq!(over(&mut scratch), fresh, "another list's draw");
}
