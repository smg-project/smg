//! A draw taken up: told that a naming fills its cap by a host that may be
//! asked again, a draw whose filters keep no holder named makes no
//! decision, and the host's next ask takes that draw up where it stopped.
//! The decision behind the two asks is the one that a single ask makes over
//! the rows of the second. No other ask takes a draw up.

use super::*;
use crate::{
    document::spec::{BestParams, PickStage},
    engine::view::Cap,
};

/// One holder of `blocks` blocks at `row`.
fn holder(row: u32, blocks: u32) -> AffinityHolder {
    AffinityHolder {
        row,
        overlap_blocks: blocks,
        predicted_blocks: 0,
    }
}

/// The rows a host names: `holders` and no warming row, with its word of
/// their cap.
fn named(holders: &[AffinityHolder], cap: Cap) -> AffinityRows<'_> {
    AffinityRows {
        holders,
        warming: &[],
        thin: false,
        mean_in_flight: None,
        tree: None,
        cap,
        drawn_reported_mean: 0.0,
        drawn_min_backlog: 0,
        drawn_flags: 0,
    }
}

/// The preset's document under a sample of two, applied.
fn sample_of_two() -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.pick = PickStage::Best(BestParams { sample: 2 }).into();
    applied_of(document)
}

/// A draw that made no decision is taken up by its host's next ask, and no
/// value of the seed is drawn twice. Twenty-four workers under a sample of
/// two, whose two named holders are over their thresholds: the draw keeps
/// rows, its filters refuse both holders, and it answers that they were
/// asked. Then every worker is over its thresholds: the draw keeps
/// nobody, the filters are asked about both holders behind it, and the
/// answer is the same. Either way the host names a holder behind them and
/// asks once more. At every seed that decision is the one a single ask
/// makes over the second naming, target for target and in its trace.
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
            live.write::<false>(workers[fixed.position as usize].as_ref(), row);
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

/// A draw that kept nobody asks the filters about the holders named, and
/// the pass decides at once where one passes. Every worker but the second
/// holder is over its thresholds. At every seed the decision is the one
/// that the plain decision makes over the same naming, whether the draw
/// kept the holder or kept nobody: no answer asks again.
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
        live.write::<false>(workers[fixed.position as usize].as_ref(), row);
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

/// A draw is taken up by the ask behind its answer and by no other. One
/// that another request's seed left is dropped: the first request's host
/// never asked again, and a request of another seed decides as it does
/// over buffers that hold nothing. One that the same seed left is dropped
/// too by an ask that says nothing of following an answer. A decision of
/// another seed ran on the buffers in between, so the rows that the draw
/// kept are gone: the ask draws for itself, and decides as over buffers
/// that hold nothing. The ask behind it finds no draw to take. One that the
/// same seed left over another list is dropped as well: the rows it kept
/// are that list's.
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
        live.write::<false>(workers[fixed.position as usize].as_ref(), row);
    };
    let (full, behind) = ([holder(0, 4), holder(1, 4)], [holder(5, 2)]);
    let mut facts = single();
    facts.now_micros = live.now_micros();
    facts.named = Some(named(&full, Cap::Filled));
    let drawn = engine.drawn_for(&facts, &unsaid, pool.len());
    let drawn = drawn.expect("a request that names rows is its draw's");
    let mut rows = vec![Candidate::default(); pool.len()];
    // One ask: by the decision that may answer to ask again (`again`), or
    // by the plain one.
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
    // Another seed's ask behind an answer.
    let mut scratch = Scratch::default();
    assert_eq!(ask(true, &facts, &mut scratch).asks_again(), Some(true));
    let mut other = facts;
    other.seed += 1;
    other.named = Some(named(&behind, Cap::ReadPast));
    let behind_another = ask(true, &other, &mut scratch);
    assert_eq!(behind_another, ask(true, &other, &mut Scratch::default()));
    // The same seed's ask that says nothing of an answer, behind a plain
    // decision of the other seed on the same buffers. Then the ask behind
    // an answer: the draw was dropped, so it finds none.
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
    // The same seed's ask behind an answer, over another list: the draw
    // that stands is the first list's, and the ask draws for itself.
    assert_eq!(ask(true, &facts, &mut scratch).asks_again(), Some(true));
    let apart = fleet(16);
    let short = PoolRecords::new(&apart, &spec, &clock);
    let unsaid = short.facts(&live, false);
    let mut write = |fixed: &Candidate, row: &mut Candidate| {
        *row = *fixed;
        live.write::<false>(apart[fixed.position as usize].as_ref(), row);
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

/// `stated_report` filters stale DP ranks out of aggregated multi-rank reports
/// (`partial_ranks: true`) so a fresh heartbeat on one rank cannot keep
/// another rank's stale queue alive, preserves a fresh rank's real waiting
/// queue even when another rank is stale, and dates staggered fresh ranks by
/// the newest rank sample to avoid double-counting post-sample dispatches.
#[test]
fn stated_report_dates_multi_rank_row_by_oldest_rank_sample() {
    use smg_worker::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};

    use crate::engine::view::Role;

    let clock = DecisionClock::new();
    let now = Instant::now();
    let stale_at = now - Duration::from_secs(5);
    let fresh_idle_stale_queue = WorkerLoadResponse {
        dp_rank_count: 2,
        sampled_at: Some(now),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                num_waiting_uncached_tokens: 0,
                sampled_at: Some(now),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 4,
                num_waiting_reqs: 2,
                num_waiting_uncached_tokens: 32_768,
                sampled_at: Some(stale_at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (row, _) = stated_report(&fresh_idle_stale_queue, now, Role::Prefill, &clock);
    assert!(row.partial_ranks, "stale rank dropped into partial row");
    assert_eq!(
        row.waiting_uncached_tokens, 0,
        "stale rank's waiting queue must be excluded when another rank pushes freshly"
    );

    let fresh_queue_stale_idle = WorkerLoadResponse {
        dp_rank_count: 2,
        sampled_at: Some(now),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                num_waiting_reqs: 2,
                num_waiting_uncached_tokens: 32_768,
                sampled_at: Some(now),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 0,
                sampled_at: Some(stale_at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (row, sampled_at_micros) =
        stated_report(&fresh_queue_stale_idle, now, Role::Prefill, &clock);
    assert!(row.partial_ranks, "partial lower bound flagged");
    assert_eq!(
        row.waiting_uncached_tokens, 32_768,
        "fresh rank's waiting queue must be preserved even when another rank is stale"
    );
    assert_eq!(sampled_at_micros, clock.micros(now));

    let earlier_fresh = now - Duration::from_millis(200);
    let staggered_fresh = WorkerLoadResponse {
        dp_rank_count: 2,
        sampled_at: Some(now),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 0,
                sampled_at: Some(earlier_fresh),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 10,
                sampled_at: Some(now),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (row, sampled_at_micros) = stated_report(&staggered_fresh, now, Role::Prefill, &clock);
    assert!(!row.partial_ranks, "both ranks fresh");
    assert_eq!(row.running, 10);
    assert_eq!(
        sampled_at_micros,
        clock.micros(now),
        "staggered fresh ranks must date the row at the newest rank sample"
    );
}
