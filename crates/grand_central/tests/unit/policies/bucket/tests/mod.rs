use std::sync::mpsc;

use super::*;
use crate::{
    document::PolicySpec,
    engine::{
        decision::{Pair, Pick, Target, Targets},
        view::{self, Health},
        Constraints, PoolFacts, Scratch,
    },
    stages::{retired_workers::RETIRED_WORKER_TTL, StageRegistry},
};

mod bookings;
mod cuts;
mod dispatches;
mod fences;
mod kept;
mod membership;
mod placement;
mod retirement;
mod threshold_and_cut;

const SECOND: u64 = 1_000_000;
const NEVER: u32 = u32::MAX;

fn scorer(abs_threshold: u32, rel_threshold: f32, interval_s: u32) -> Bucket {
    Bucket::new(&BucketParams {
        abs_threshold: Some(abs_threshold),
        rel_threshold: Some(rel_threshold),
        adjust_interval_s: Some(interval_s),
        ..BucketParams::default()
    })
}

fn pool(workers: u32) -> Vec<Candidate> {
    (0..workers)
        .map(|row| Candidate {
            position: row,
            id: WorkerId(100 + u64::from(row)),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect()
}

fn all(pool: &[Candidate]) -> Vec<u32> {
    (0..pool.len() as u32).collect()
}

fn prefill(model: &str, tokens: u32, now_micros: u64) -> RequestFacts<'_> {
    RequestFacts {
        model,
        phase: Phase::Prefill,
        prompt_tokens: tokens,
        now_micros,
        ..RequestFacts::default()
    }
}

fn led_by(
    scorer: &Bucket,
    facts: &RequestFacts<'_>,
    pool: &[Candidate],
    kept: &[u32],
) -> Option<u32> {
    let mut out = vec![0.5; kept.len()];
    assert_eq!(
        scorer.score(facts, pool, kept, &mut out),
        TieBand::NORMALIZED
    );
    let leads: Vec<u32> = kept
        .iter()
        .zip(&out)
        .filter(|&(_, &score)| score > 0.5)
        .map(|(&row, _)| row)
        .collect();
    if let Some(&first) = leads.first() {
        assert!(
            leads
                .iter()
                .all(|&row| pool[row as usize].id == pool[first as usize].id),
            "{out:?}"
        );
    }
    assert!(
        out.iter()
            .all(|&score| score.to_bits() == 0f32.to_bits() || score.to_bits() == 1f32.to_bits()),
        "{out:?}"
    );
    leads.first().copied()
}

fn led(scorer: &Bucket, pool: &[Candidate], tokens: u32, now_micros: u64) -> Option<u32> {
    led_by(scorer, &prefill("m", tokens, now_micros), pool, &all(pool))
}

fn book(scorer: &Bucket, pool: &[Candidate], row: u32, tokens: u32, at_micros: u64) {
    let lease = Lease {
        tokens,
        issued_micros: at_micros,
        ..Lease::default()
    };
    issue(scorer, pool, row, &lease);
}

fn issue(scorer: &Bucket, pool: &[Candidate], row: u32, lease: &Lease) {
    let mut targets = Targets::new();
    targets.push(Target {
        position: row,
        id: pool[row as usize].id,
        dp_rank: 0,
        pair: None,
    });
    let decision = Decision::Pick(Pick {
        targets,
        ..Pick::default()
    });
    scorer.on_decision_issued(lease, &decision);
}

fn of(scorer: &Bucket, model: &str) -> Partition {
    Arc::clone(
        scorer
            .partitions
            .load()
            .get(model)
            .expect("the model's partition"),
    )
}

fn kept_of(scorer: &Bucket, model: &str) -> Vec<WorkerId> {
    let partition = of(scorer, model);
    let pool = partition.lock();
    assert!(
        pool.away.windows(2).all(|pair| pair[0] < pair[1]),
        "the kept places ascend: {:?}",
        pool.away
    );
    assert_eq!(pool.open, open_of(&pool), "the open ranges");
    pool.members[pool.shown()..]
        .iter()
        .map(|member| member.id)
        .collect()
}

fn open_of(pool: &Pool) -> Vec<Range> {
    let shown = pool.shown() as u32;
    let mut open: Vec<Range> = Vec::new();
    for (at, range) in pool.ranges.iter().enumerate() {
        let serves = (0..=at)
            .rev()
            .chain(at + 1..pool.ranges.len())
            .map(|at| pool.ranges[at].member)
            .find(|&member| member < shown);
        let Some(member) = serves else {
            continue;
        };
        match open.last_mut() {
            Some(last) if last.member == member => last.upper = range.upper,
            _ => open.push(Range { member, ..*range }),
        }
    }
    open
}

fn listed_under(scorer: &Bucket, id: WorkerId) -> usize {
    scorer.listed.load().get(&id).map_or(0, Vec::len)
}

fn in_order(pool: &Pool) -> Vec<usize> {
    Pool::in_order(&pool.away, pool.members.len())
        .map(|member| member as usize)
        .collect()
}

fn ranges(scorer: &Bucket) -> Vec<(u32, u32, u32)> {
    let partition = of(scorer, "m");
    let pool = partition.lock();
    let order = in_order(&pool);
    assert_eq!(pool.open, open_of(&pool), "the open ranges");
    pool.ranges
        .iter()
        .map(|range| {
            let place = order
                .iter()
                .position(|&member| member == range.member as usize)
                .expect("a range names a member");
            (place as u32, range.lower, range.upper)
        })
        .collect()
}

fn loads(scorer: &Bucket) -> (Vec<u64>, u64) {
    let partition = of(scorer, "m");
    let pool = partition.lock();
    (
        in_order(&pool)
            .into_iter()
            .map(|member| pool.members[member].load)
            .collect(),
        pool.total,
    )
}

fn booked(abs_threshold: u32, rel_threshold: f32, tokens: &[u32]) -> (Bucket, Vec<Candidate>) {
    let scorer = scorer(abs_threshold, rel_threshold, 5);
    let pool = pool(tokens.len() as u32);
    led(&scorer, &pool, 0, SECOND);
    for (row, &tokens) in tokens.iter().enumerate() {
        if tokens > 0 {
            book(&scorer, &pool, row as u32, tokens, SECOND);
        }
    }
    (scorer, pool)
}

fn three_classes() -> (Bucket, Vec<Candidate>) {
    let scorer = scorer(NEVER, 1.5, 5);
    let pool = pool(3);
    led(&scorer, &pool, 0, 10 * SECOND);
    for (row, tokens, count) in [(0, 100, 10), (1, 400, 5), (2, 1_500, 2)] {
        for _ in 0..count {
            book(&scorer, &pool, row, tokens, 11 * SECOND);
        }
    }
    (scorer, pool)
}
