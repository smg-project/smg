//! Compare decisions with and without a spec's `has-room` filter. With the rule,
//! filters run individually. `scored` tests the whole pool before ranking by least load.
//! `drawn` uses `power-of-two` with fresh seeds. At 64 and 512 rows it can draw before
//! filtering, while at eight it reads the whole pool. A separate target keeps these
//! rows out of the `decision` gate.

#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a document that fails to validate is a bug the unit tests catch"
)]

#[expect(
    dead_code,
    reason = "this bench builds its engine from a document; `common::engine_of` serves the decision and contention benches"
)]
#[path = "../common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{build_view, fleet};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use smg_grand_central::{
    document::{PolicySpec, API_VERSION},
    engine::{Candidate, Constraints, Engine, PoolFacts, RequestFacts, Scratch, Target},
    load::{SignalCell, SignalCells},
    stages::Lifecycle,
    tracking::{Lease, Side},
};

const SIZES: [usize; 3] = [8, 64, 512];

const RULE: &str = r#"{"has-room":{"used":{"load.resident_tokens":1,"sent.tokens":1,"request.prompt_tokens":1},"capacity_per_worker":200000,"headroom":0.05}}"#;

const SIGNAL_RULE: &str = r#"{"has-room":{"used":{"signal.kv_tokens_used":1,"sent.tokens":1,"request.prompt_tokens":1},"capacity_per_worker":"signal.kv_tokens_capacity","headroom":0.05}}"#;

/// Signals sort by name. Capacity must occupy column 0 and usage column 1.
const SIGNALS: &str =
    r#""signals":{"kv_tokens_capacity":{"unit":"tokens"},"kv_tokens_used":{"unit":"tokens"}},"#;

fn policy(with_rule: bool, drawn: bool) -> Engine {
    policy_of("", if with_rule { RULE } else { "" }, drawn)
}

fn policy_of(signals: &str, rule: &str, drawn: bool) -> Engine {
    let rule = if rule.is_empty() {
        String::new()
    } else {
        format!(",{rule}")
    };
    let pick = if drawn { "power-of-two" } else { "best" };
    let document: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"{API_VERSION}",{signals}"profiles":{{"p":{{"filter":["healthy","not-overloaded"{rule},"not-tried"],"score":["least-load"],"pick":"{pick}"}}}}}}"#
    ))
    .expect("a policy document");
    document.validate().expect("a valid policy")
}

/// Scale resident tokens so the 190,000-token bound falls near 75% cache use.
/// Roughly one row in six exceeds it with the request included.
fn rows(n: usize) -> Vec<Candidate> {
    let mut view = Vec::with_capacity(n);
    build_view(&fleet(n), &mut view);
    for row in &mut view {
        if let Some(load) = &mut row.load {
            load.resident_tokens = u32::from(load.kv_usage_permille) * 250;
            load.resident_counted = true;
        }
    }
    view
}

/// Match [`RULE`] in both usage and capacity so [`SIGNAL_RULE`] keeps the same rows,
/// including when both count sends since the report.
fn signal_cells(rows: &[Candidate]) -> SignalCells {
    let mut cells = Vec::with_capacity(rows.len() * 2);
    for row in rows {
        let used = row.load.as_ref().map_or(0, |load| load.resident_tokens);
        let sampled_at_micros = row.load_sampled_at_micros;
        for value in [200_000.0, f64::from(used)] {
            cells.push(SignalCell::of(value, sampled_at_micros));
        }
    }
    SignalCells::new(cells, 2)
}

/// Date each send after every sample so the rule still counts it at each decision.
fn send_each(engine: &Engine, rows: &[Candidate]) {
    let mut lease = Lease::default();
    lease.issued_micros = 999_500;
    lease.tokens = 379;
    for row in rows {
        let mut target = Target::default();
        target.id = row.id;
        target.dp_rank = row.dp_rank;
        engine.on_dispatched(&lease, &target, Side::Single, 0);
    }
}

fn paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/has_room");
    let cells = [
        ("scored_without", false, false, false),
        ("scored_with_rule", true, false, false),
        ("scored_with_sends", true, false, true),
        ("drawn_without", false, true, false),
        ("drawn_with_rule", true, true, false),
        ("drawn_with_sends", true, true, true),
    ];
    for &n in &SIZES {
        let view = rows(n);
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        // Every row of the bench's fleet reports a rate.
        pool.reported = true;
        let cx = Constraints::default();
        for (path, with_rule, drawn, sends) in cells {
            let engine = policy(with_rule, drawn);
            if sends {
                send_each(&engine, &view);
            }
            let mut scratch = Scratch::new();
            group.bench_with_input(BenchmarkId::new(path, n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    let mut facts = RequestFacts::default();
                    facts.model = "m";
                    facts.prompt_tokens = 512;
                    facts.seed = seed;
                    facts.now_micros = 1_000_000;
                    engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
        let stated = signal_cells(&view);
        for (path, drawn, sends) in [
            ("scored_with_signals", false, false),
            ("scored_with_signal_sends", false, true),
            ("drawn_with_signals", true, false),
            ("drawn_with_signal_sends", true, true),
        ] {
            let engine = policy_of(SIGNALS, SIGNAL_RULE, drawn);
            if sends {
                send_each(&engine, &view);
            }
            let mut scratch = Scratch::new();
            group.bench_with_input(BenchmarkId::new(path, n), &n, |b, _| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    let mut facts = RequestFacts::default();
                    facts.model = "m";
                    facts.prompt_tokens = 512;
                    facts.seed = seed;
                    facts.now_micros = 1_000_000;
                    facts.signal_cells = Some(&stated);
                    engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, paths);
criterion_main!(benches);
