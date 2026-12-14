//! A pair decision checks for partners before running the profiles. Fleets vary class
//! compatibility over the same 128 prefill and 384 decode rows. Each decode occurs once.
//!
//! - `number` and `number_apart` pair by number, with one and 128 classes per side.
//!   Compare `one` and `apart` for the same pairings through a table.
//! - In `four`, each prefill class has two decode classes and shares one with a neighbour.
//! - `overlap` adds a common class of 256 decodes to each prefill's own partner class.
//! - `widest` maximizes the table here. Each prefill lists all but one of 384 decode classes.
//!
//! All prefills are routable. In `open`, most decodes are routable. In `last`, only the
//! last decode is routable. With a table, each search stops at its class or the list end.
//! In `closed`, no decode is routable. The decision sheds and uses the routable prefills'
//! pairings to name the decode stage.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

#[expect(
    dead_code,
    reason = "this bench builds its engine from the pair presets; `common::engine_of` serves the decision and contention benches"
)]
#[path = "../common/mod.rs"]
mod common;

use std::hint::black_box;

use common::{build_view, fleet};
use criterion::{criterion_group, criterion_main, Criterion};
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, Constraints, PairPools, PairTable, PoolFacts, RequestFacts, Scratch},
};

const PREFILLS: u32 = 128;
const DECODES: u32 = 384;

/// Empty `lists` means no table.
struct Fleet {
    name: &'static str,
    prefill_class: fn(u32) -> u32,
    decode_class: fn(u32) -> u32,
    lists: Vec<Vec<u32>>,
}

fn fleets() -> Vec<Fleet> {
    let own = |position: u32| position + 1;
    vec![
        Fleet {
            name: "number",
            prefill_class: |_| 1,
            decode_class: |_| 1,
            lists: Vec::new(),
        },
        Fleet {
            name: "number_apart",
            prefill_class: own,
            decode_class: |position| position % PREFILLS + 1,
            lists: Vec::new(),
        },
        Fleet {
            name: "one",
            prefill_class: |_| 1,
            decode_class: |_| 1,
            lists: vec![vec![1]],
        },
        Fleet {
            name: "four",
            prefill_class: |position| position % 4 + 1,
            decode_class: |position| match position % 4 {
                3 => 5 + position / 4 % 2,
                _ => position / 4 % 4 + 1,
            },
            lists: (1..=4)
                .map(|class| vec![class, 5 + (class - 1) / 2])
                .collect(),
        },
        Fleet {
            name: "apart",
            prefill_class: own,
            decode_class: |position| position % PREFILLS + 1,
            lists: (1..=PREFILLS).map(|class| vec![class]).collect(),
        },
        Fleet {
            name: "overlap",
            prefill_class: own,
            decode_class: |position| (position + 1).min(PREFILLS + 1),
            lists: (1..=PREFILLS)
                .map(|class| vec![class, PREFILLS + 1])
                .collect(),
        },
        Fleet {
            name: "widest",
            prefill_class: own,
            decode_class: own,
            lists: (1..=PREFILLS)
                .map(|class| (1..=DECODES).filter(|&listed| listed != class).collect())
                .collect(),
        },
    ]
}

fn rows(n: u32, class: fn(u32) -> u32) -> Vec<Candidate> {
    let mut rows = Vec::new();
    build_view(&fleet(n as usize), &mut rows);
    for row in &mut rows {
        row.pair_class = class(row.position);
        row.has_capacity = true;
        row.has_room = true;
    }
    rows
}

fn facts(seed: u64) -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.model = "m";
    facts.prompt_tokens = 512;
    facts.seed = seed;
    facts.now_micros = 1_000_000;
    facts
}

#[expect(clippy::print_stdout, reason = "the sizes are the bench's report")]
fn pair_table(c: &mut Criterion) {
    let engine = PolicySpec::pair_presets("least_load", "least_load")
        .expect("the pair spec")
        .validate()
        .expect("the engine");
    let mut pool = PoolFacts::default();
    pool.pool_size = PREFILLS + DECODES;
    pool.generation = 1;
    let cx = Constraints::default();
    let mut group = c.benchmark_group("engine/pair_table");
    for fleet in fleets() {
        let ends: Vec<u32> = fleet
            .lists
            .iter()
            .scan(0u32, |end, list| {
                *end += list.len() as u32;
                Some(*end)
            })
            .collect();
        let classes = fleet.lists.concat();
        let mut prefills = rows(PREFILLS, fleet.prefill_class);
        for prefill in &mut prefills {
            prefill.health.healthy = true;
        }
        let open = rows(DECODES, fleet.decode_class);
        println!(
            "engine/pair_table/sizes/{}: prefill_classes={} decode_classes={} entries={} table_bytes={} decode_rows={}",
            fleet.name,
            prefills.iter().map(|row| row.pair_class).max().unwrap_or(0),
            open.iter().map(|row| row.pair_class).max().unwrap_or(0),
            classes.len(),
            4 * (ends.len() + classes.len()),
            open.len(),
        );
        let mut closed = open.clone();
        for decode in &mut closed {
            decode.health.healthy = false;
        }
        let mut last = closed.clone();
        if let Some(decode) = last.last_mut() {
            decode.health.healthy = true;
        }
        for (state, decodes) in [("open", &open), ("last", &last), ("closed", &closed)] {
            let mut pools = PairPools::default();
            pools.prefills = &prefills;
            pools.decodes = decodes;
            pools.table = PairTable::new(&ends, &classes);
            let mut scratch = Scratch::new();
            let probe = engine.decide_pair(&facts(0), &pool, pools, &cx, &cx, &mut scratch);
            assert_eq!(
                probe.pick().is_some(),
                state != "closed",
                "{}/{state}: {probe:?}",
                fleet.name
            );
            group.bench_function(format!("{}/{state}", fleet.name), |b| {
                let mut seed = 0u64;
                b.iter(|| {
                    seed += 1;
                    engine.decide_pair(
                        &facts(seed),
                        &pool,
                        black_box(pools),
                        &cx,
                        &cx,
                        &mut scratch,
                    )
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, pair_table);
criterion_main!(benches);
