//! The gate times view builds and decisions, plus spec parsing and validation at apply time.
//! Its synthetic fleet models a host's routing state. Fresh seeds exercise drawing pickers.
//! `.github/bench-gates/grand-central-engine.toml` runs this binary three times per side.
//! See `epd` for encode decisions and ring membership, and `bucket` for its separate gate.
#![expect(
    clippy::expect_used,
    reason = "a bench's setup has no caller to answer; a preset that fails to validate is a bug the unit tests catch"
)]

mod common;
#[path = "common/placed.rs"]
mod placed;
#[path = "common/preset.rs"]
mod preset;

use std::hint::black_box;

use common::{build_view, engine_of, fleet};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
    Throughput,
};
use placed::page_start_buffer;
use preset::SIZES;
use smg_grand_central::{
    document::{PolicySpec, PRESETS},
    engine::{
        Constraints, Decision, Identity, LiftedVeto, ModelFingerprint, PoolFacts, RequestFacts,
        Scratch, Target,
    },
    stages::Lifecycle,
    tracking::{Lease, Side},
};

fn view_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/view_build");
    for &n in &SIZES {
        let fleet = fleet(n);
        // Page boundaries affect timing, so both sides of the gate time a page-aligned buffer.
        let mut out = page_start_buffer(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                build_view(black_box(&fleet), &mut out);
                black_box(&out);
                out.len()
            });
        });
    }
    group.finish();
}

fn decide(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine/decide");
    for &name in PRESETS.iter().filter(|&&name| name != "bucket") {
        preset::rows(&mut group, name);
    }
    // Model the interval between reports. Each reporting row's credit postdates its sample,
    // so every decision reads and ages the credit without releasing it.
    let engine = engine_of("least_load");
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        let mut lease = Lease::default();
        lease.issued_micros = 1_000_000;
        lease.tokens = 512;
        for c in &view {
            let mut target = Target::default();
            target.position = c.position;
            target.id = c.id;
            target.dp_rank = c.dp_rank;
            target.pair = None;
            engine.on_dispatched(&lease, &target, Side::Single, 0);
        }
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        group.bench_with_input(BenchmarkId::new("least_load_credited", n), &n, |b, _| {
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
    // With all rows overloaded, retrying with the veto lifted steers to the fewest
    // requests in flight. The gate uses these sources for both engines. Omit the row
    // if an engine fails to steer so a base that sheds leaves the row marked new.
    let engine = engine_of("least_load");
    for &n in &SIZES {
        let fleet = fleet(n);
        let mut view = Vec::with_capacity(n);
        build_view(&fleet, &mut view);
        for row in &mut view {
            row.health.overloaded = true;
        }
        let mut scratch = Scratch::new();
        let mut pool = PoolFacts::default();
        pool.pool_size = n as u32;
        pool.generation = 1;
        let cx = Constraints::default();
        let mut asked = RequestFacts::default();
        asked.model = "m";
        asked.prompt_tokens = 512;
        asked.now_micros = 1_000_000;
        let steers = matches!(
            engine.decide(&asked, &pool, &view, &cx, &mut scratch),
            Decision::Pick(pick) if pick.trace.lifted == LiftedVeto::Overload
        );
        if !steers {
            continue;
        }
        group.bench_with_input(BenchmarkId::new("all_vetoed", n), &n, |b, _| {
            let mut seed = 0u64;
            b.iter(|| {
                seed += 1;
                let mut facts = asked;
                facts.seed = seed;
                engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
            });
        });
    }
    keyed(&mut group);
    group.finish();
}

/// Both keyed rows supply a fingerprint. Without it, the host pays for a pass over
/// the model name per keyed decision, a cost these rows exclude.
const KEYED_MODEL: &str = "acme/assistant-large-instruct-v2";

/// A hit uses the pin written at dispatch. At 40 ms per miss, each of 64 keys recurs
/// after 2.56 s, past the one-second idle limit. Misses time assignment and the claim.
fn keyed(group: &mut BenchmarkGroup<'_, WallTime>) {
    let n = 8;
    let fleet = fleet(n);
    let mut view = Vec::with_capacity(n);
    build_view(&fleet, &mut view);
    let mut scratch = Scratch::new();
    let mut pool = PoolFacts::default();
    pool.pool_size = n as u32;
    pool.generation = 1;
    let cx = Constraints::default();

    let model_fingerprint = ModelFingerprint::of(KEYED_MODEL);
    let engine = engine_of("manual");
    let mut hit = RequestFacts::default();
    hit.model = KEYED_MODEL;
    hit.model_fingerprint = model_fingerprint;
    hit.prompt_tokens = 512;
    hit.session_key = Identity::hashed(0x5e55_10f1);
    hit.now_micros = 1_000_000;
    let decision = engine.decide(&hit, &pool, &view, &cx, &mut scratch);
    let pick = decision.pick().expect("a keyed pick");
    let target = *pick.targets.first().expect("a target");
    let mut lease = Lease::default();
    lease.session = hit.session();
    lease.session_verdict = pick.session_verdict;
    lease.issued_micros = hit.now_micros;
    lease.tokens = hit.prompt_tokens;
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    group.bench_with_input(BenchmarkId::new("manual_keyed_hit", n), &n, |b, _| {
        let mut seed = 0u64;
        b.iter(|| {
            seed += 1;
            let mut facts = hit;
            facts.seed = seed;
            engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
        });
    });

    let mut spec = PolicySpec::preset("manual").expect("the preset");
    let rule = spec
        .sessions
        .get_mut("manual")
        .expect("the preset's sessions rule");
    rule.ttl_s = 1;
    rule.sweep_s = 1;
    let engine = spec.validate().expect("the preset validates");
    // Let the host sweep so timed reads never walk the table.
    engine.sessions().sweep_due(0);
    // Keep time advancing through warm-up. Restarting the clock would find every key pinned.
    let mut turn = 0u64;
    group.bench_with_input(BenchmarkId::new("manual_keyed_miss", n), &n, |b, _| {
        b.iter(|| {
            turn += 1;
            let mut facts = RequestFacts::default();
            facts.model = KEYED_MODEL;
            facts.model_fingerprint = model_fingerprint;
            facts.prompt_tokens = 512;
            facts.session_key = Identity::hashed(1 + (turn & 63));
            facts.seed = turn;
            facts.now_micros = 1_000_000 + turn * 40_000;
            engine.decide(&facts, &pool, black_box(&view), &cx, &mut scratch)
        });
    });
}

/// Sized like the largest acceptance case, minus the pair binding added by [`spec_document`].
const SPEC_DOCUMENT: &str = r#"{
  "apiVersion": "smg.policy/v1",
  "generation": 4,
  "view": { "headers": ["x-session-id", "x-smg-routing-key"], "block_size": 128, "boundaries": [256, 1024, 4096], "max_block_hashes": 256 },
  "index": { "*": { "kind": "hash", "ttl_s": 300, "max_size": 67108864, "sweep_s": 120 }, "chat-*": { "max_size": 1048576 } },
  "profiles": {
    "prefill": { "filter": ["healthy", "not-overloaded", "has-capacity", "not-tried"], "score": [{ "least-load": { "kv_pressure_weight": 0.3, "mean_prefill_tokens": 2048, "default_throughput": 1500 } }, "session-affinity"], "pick": "best" },
    "decode": { "filter": ["healthy", "not-overloaded", "has-room", "not-tried"], "score": ["least-load"], "pick": "power-of-two" },
    "default": { "filter": ["healthy", "not-overloaded", "not-tried"], "score": [{ "least-load": { "weight": 0.3 } }, { "least-requests": { "weight": 0.7 } }, "prefix-affinity"], "pick": "best" }
  },
  "plans": { "pd-pair": { "pairing": "strict" } },
  "bindings": [
    { "match": { "model": "*" }, "profile": "default", "overload": { "enabled": false } }
  ]
}"#;

/// The gate's two builds may use different pair binding layouts. Each supplies its own
/// binding for `pd/*` ahead of the default, using this spec's prefill and decode profiles.
fn spec_document() -> String {
    let mut spec: PolicySpec = serde_json::from_str(SPEC_DOCUMENT).expect("the document parses");
    let pair = PolicySpec::pair_presets("least_load", "least_load").expect("the pair presets");
    let mut pair = pair
        .bindings
        .into_iter()
        .next()
        .expect("the pair's binding");
    "pd/*".clone_into(&mut pair.matcher.model);
    pair.overload = serde_json::from_str(r#"{ "enabled": true, "shed_when_all_vetoed": true }"#)
        .expect("the pair's overload block");
    spec.bindings.insert(0, pair);
    serde_json::to_string_pretty(&spec).expect("the document's text")
}

fn spec_parse_validate(c: &mut Criterion) {
    let document = spec_document();
    let mut group = c.benchmark_group("engine/spec");
    group.throughput(Throughput::Bytes(document.len() as u64));
    group.bench_function("parse_validate", |b| {
        b.iter(|| {
            let spec: PolicySpec =
                serde_json::from_str(black_box(&document)).expect("the document parses");
            spec.validate().expect("the document validates")
        });
    });
    group.finish();
}

criterion_group!(benches, view_build, decide, spec_parse_validate);
criterion_main!(benches);
