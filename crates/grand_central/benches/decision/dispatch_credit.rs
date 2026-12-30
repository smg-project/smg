#![expect(
    clippy::expect_used,
    reason = "the benchmark requires a valid policy to measure a decision"
)]

use std::{hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};
use smg_grand_central::{
    document::{PolicySpec, API_VERSION},
    engine::{
        Candidate, Constraints, Engine, PoolFacts, RequestFacts, Scorer, Scratch, Target, TieBand,
        WorkerId,
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{DispatchCredit, Lease, Side},
};

const TTL_MS: u32 = 53;
const SENT_AT: u64 = 234_100;

#[derive(Debug)]
struct SentScore(Arc<DispatchCredit>);

impl Lifecycle for SentScore {}

impl Scorer for SentScore {
    fn name(&self) -> &'static str {
        "sent-score"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let reads = self.0.pass(facts);
        for (&index, score) in kept.iter().zip(out) {
            let sent = reads.counts(&candidates[index as usize]);
            *score = 1.0 / (1.0 + sent.requests as f32 + sent.tokens as f32 / 1024.0);
        }
        TieBand::NORMALIZED
    }
}

#[derive(Debug)]
struct SentWhole(Arc<DispatchCredit>);

impl Lifecycle for SentWhole {}

impl Scorer for SentWhole {
    fn name(&self) -> &'static str {
        "sent-whole"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let reads = self.0.pass(facts);
        for (&index, score) in kept.iter().zip(out) {
            let sent = reads.of(&candidates[index as usize]);
            let tokens = sent.tokens as f32 / 1024.0 + sent.unsized_requests as f32;
            *score = 1.0 / (1.0 + sent.requests as f32 + tokens);
        }
        TieBand::NORMALIZED
    }
}

fn registered(name: &str) -> Engine {
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("sent-score", |build| {
            Ok(Box::new(SentScore(build.dispatch_credit())))
        })
        .expect("a free name")
        .scorer_with("sent-whole", |build| {
            Ok(Box::new(SentWhole(build.dispatch_credit())))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": API_VERSION,
        "profiles": {
            "work": { "sent_ttl_ms": TTL_MS, "score": [name], "pick": "best" }
        }
    }))
    .expect("a document");
    document.validate_in(&catalog, &[]).expect("validates")
}

fn engine() -> Engine {
    registered("sent-score")
}

fn whole() -> Engine {
    registered("sent-whole")
}

fn least_cost() -> Engine {
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": API_VERSION,
        "profiles": {
            "work": {
                "sent_ttl_ms": TTL_MS,
                "score": [{ "least-cost": { "terms": {
                    "candidate.in_flight": 177, "sent.requests": 1000, "sent.tokens": 1
                } } }],
                "pick": "best"
            }
        }
    }))
    .expect("a document");
    document.validate().expect("validates")
}

fn fill(engine: &Engine, rows: &[Candidate]) {
    let mut lease = Lease::default();
    lease.issued_micros = SENT_AT;
    lease.tokens = 379;
    for row in rows {
        let mut target = Target::default();
        target.id = row.id;
        target.dp_rank = row.dp_rank;
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
}

fn cells(c: &mut Criterion, group: &str, engine: fn() -> Engine, in_flight_cycle: u32) {
    let mut group = c.benchmark_group(group);
    for n in [8, 64, 512] {
        let rows: Vec<_> = (0..n)
            .map(|position| {
                let mut row = Candidate::default();
                row.position = position;
                row.id = WorkerId(1003 + u64::from(position));
                row.in_flight = position % in_flight_cycle;
                row
            })
            .collect();
        let mut pool = PoolFacts::default();
        pool.pool_size = n;
        let mut facts = RequestFacts::default();
        facts.now_micros = SENT_AT + 911;
        let constraints = Constraints::default();
        let engine = engine();
        let mut scratch = Scratch::new();
        group.bench_function(BenchmarkId::new("no_sends", n), |b| {
            b.iter(|| engine.decide(&facts, &pool, black_box(&rows), &constraints, &mut scratch));
        });
        fill(&engine, &rows);
        group.bench_function(BenchmarkId::new("held_sends", n), |b| {
            b.iter(|| engine.decide(&facts, &pool, black_box(&rows), &constraints, &mut scratch));
        });

        facts.now_micros = SENT_AT + u64::from(TTL_MS) * 1000;
        // The cutoff empties each row, so put the send back before timing the next decision.
        let _ = engine.decide(&facts, &pool, &rows, &constraints, &mut scratch);
        group.bench_function(BenchmarkId::new("expired_sends", n), |b| {
            b.iter_batched(
                || fill(&engine, &rows),
                |()| engine.decide(&facts, &pool, black_box(&rows), &constraints, &mut scratch),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

fn least_load(reader: bool) -> Engine {
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer_with("sent-score", |build| {
            Ok(Box::new(SentScore(build.dispatch_credit())))
        })
        .expect("a free name");
    let score = if reader {
        serde_json::json!(["least-load", "sent-score"])
    } else {
        serde_json::json!(["least-load"])
    };
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": API_VERSION,
        "profiles": { "work": { "score": score, "pick": "best" } }
    }))
    .expect("a document");
    document.validate_in(&catalog, &[]).expect("validates")
}

/// Out of line, so a count by function can name the timed part.
#[inline(never)]
fn tell_each(engine: &Engine, lease: &Lease, targets: &[Target]) {
    for target in targets {
        engine.on_dispatched(lease, target, Side::Single, 0);
    }
}

fn dispatch(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_sent/dispatch");
    let mut lease = Lease::default();
    lease.issued_micros = SENT_AT;
    lease.tokens = 379;
    let targets: Vec<_> = (0..64)
        .map(|position| {
            let mut placed = Target::default();
            placed.id = WorkerId(1003 + position);
            placed
        })
        .collect();
    for (name, reader) in [("least_load", false), ("least_load_and_reader", true)] {
        group.bench_function(name, |b| {
            b.iter_batched_ref(
                || {
                    let engine = least_load(reader);
                    for target in &targets {
                        engine.on_dispatched(&lease, target, Side::Single, 0);
                    }
                    engine
                },
                |engine| tell_each(engine, black_box(&lease), &targets),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn sent(c: &mut Criterion) {
    cells(c, "policy_sent", engine, 1);
    cells(c, "policy_sent_whole", whole, 1);
    cells(c, "engine/least_cost_sent", least_cost, 17);
    dispatch(c);
}

criterion_group!(benches, sent);
criterion_main!(benches);
