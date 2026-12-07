//! The cost of judging one load report against a worker's overload
//! limits, the judgment a load monitor makes at each report and latches
//! into the veto that `not-overloaded` reads; no request reads a limit.
//! Beside it, the same report against the two threshold flags.
//!
//! Ids: `policy_overload_limits/<case>/<ranks>`, over a report of 1 rank
//! (a data-parallel-aware gateway's worker) and of 8.
//! - `thresholds`: the flags' two thresholds (`OverloadThresholds`).
//! - `flags_as_limits`: the same two as limits, `load.queued` against 48
//!   and `load.active_kv_permille` against 950.
//! - `four_limits`: four limits, two of them over the signals
//!   `kv_tokens_used` against `kv_tokens_capacity`, and a weighted sum.
//! - `four_limits_aged`: the same four, with both signals declared with a
//!   maximum age, so each report reads the clock and ages its values.
//!
//! No limit is crossed, so every limit is read: the most a report costs.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a document that fails to build is a bug the unit tests catch"
)]

use std::{hint::black_box, sync::Arc};

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use serde_json::{json, Value};
use smg_grand_central::document::PolicySpec;
use smg_worker::{
    health::overload::{OverloadLimits, OverloadThresholds},
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
};

const RANKS: [usize; 2] = [1, 8];

/// A report of `ranks` ranks, each under every limit below.
fn report(ranks: usize) -> WorkerLoadResponse {
    let rank = SchedulerLoadSnapshot {
        num_running_reqs: 40,
        num_waiting_reqs: 2,
        num_waiting_uncached_tokens: 9_000,
        token_usage: 0.7,
        active_token_usage: Some(0.6),
        num_used_tokens: 600_000,
        max_total_num_tokens: 1_000_000,
        ..Default::default()
    };
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(ranks).expect("a small count"),
        loads: vec![rank; ranks],
        ..Default::default()
    }
}

/// The decode limits `limits` build, under a document that declares the
/// two token signals as `signal`.
fn decode_under(limits: Value, signal: &Value) -> Arc<dyn OverloadLimits> {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for name in ["kv_tokens_used", "kv_tokens_capacity"] {
        let signal = serde_json::from_value(signal.clone()).expect("a signal");
        document.signals.insert(name.to_owned(), signal);
    }
    document.overload_limits =
        serde_json::from_value(json!({ "decode": limits })).expect("a well-formed section");
    let table = document.role_overload_limits().expect("the limits build");
    table.decode.expect("the decode role has limits")
}

/// The decode limits `limits` build, with the two token signals of no
/// maximum age.
fn decode(limits: Value) -> Arc<dyn OverloadLimits> {
    decode_under(limits, &json!({ "unit": "tokens" }))
}

fn judge(c: &mut Criterion) {
    let mut group = c.benchmark_group("policy_overload_limits");
    let thresholds = OverloadThresholds {
        waiting_requests: Some(48),
        token_usage: Some(0.95),
    };
    let flags = decode(json!([
        { "used": { "load.queued": 1 }, "capacity": 48 },
        { "used": { "load.active_kv_permille": 1 }, "capacity": 950 },
    ]));
    let four_limits = json!([
        { "used": { "load.queued": 1 }, "capacity": 48 },
        { "used": { "load.active_kv_permille": 1 }, "capacity": 950 },
        {
            "used": { "signal.kv_tokens_used": 1 },
            "capacity": "signal.kv_tokens_capacity",
            "headroom": 0.05,
            "reopen": 0.9,
        },
        { "used": { "load.waiting_uncached_tokens": 1, "load.running": 2000 }, "capacity": 1_000_000 },
    ]);
    let four = decode(four_limits.clone());
    let aged = decode_under(
        four_limits,
        &json!({ "unit": "tokens", "max_age_ms": 5_000 }),
    );
    for ranks in RANKS {
        let load = report(ranks);
        assert!(!thresholds.is_overloaded(&load));
        assert_eq!(flags.crossed(&load, false), None);
        assert_eq!(four.crossed(&load, false), None);
        assert_eq!(aged.crossed(&load, false), None);
        group.bench_with_input(BenchmarkId::new("thresholds", ranks), &load, |b, load| {
            b.iter(|| black_box(thresholds.is_overloaded(black_box(load))));
        });
        group.bench_with_input(
            BenchmarkId::new("flags_as_limits", ranks),
            &load,
            |b, load| {
                b.iter(|| black_box(flags.crossed(black_box(load), false)));
            },
        );
        group.bench_with_input(BenchmarkId::new("four_limits", ranks), &load, |b, load| {
            b.iter(|| black_box(four.crossed(black_box(load), false)));
        });
        group.bench_with_input(
            BenchmarkId::new("four_limits_aged", ranks),
            &load,
            |b, load| {
                b.iter(|| black_box(aged.crossed(black_box(load), false)));
            },
        );
    }
    group.finish();
}

criterion_group!(benches, judge);
criterion_main!(benches);
