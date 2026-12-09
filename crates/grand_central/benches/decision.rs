//! The engine's cost per decision: the view build and the decision at 8, 64
//! and 512 candidates, per preset, the least-load decision with a credit
//! held per row, the steer of a pool over its thresholds on every row, a
//! keyed decision on its pin and off it, and the spec's parse-and-validate
//! time at apply. Ids: `engine/view_build/<n>`,
//! `engine/decide/<preset>/<n>`,
//! `engine/decide/least_load_credited/<n>`,
//! `engine/decide/all_vetoed/<n>`,
//! `engine/decide/manual_keyed_hit/8`,
//! `engine/decide/manual_keyed_miss/8` and
//! `engine/spec/parse_validate`. The view is built from the synthetic
//! per-worker state of `common` the way a host reads its routing state; the
//! decision runs with a fresh seed per iteration so the drawing pickers draw.
//! This file is the pull-request gate's (`.github/bench-gates/grand-central-engine.toml`
//! runs the whole binary three times a side): the `epd` plan's encode
//! decisions and the ring's membership costs are the `epd` bench target, and
//! the `bucket` preset's rows the `bucket` bench target.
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
        // Where a page boundary falls in the rows' buffer is an input of
        // the build's time (`placed`): the timed buffer stands on a page's
        // start, on both sides of the gate.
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
    // The `bucket` preset's rows stand in the `bucket` bench target with the
    // rest of its cells. This binary runs at its gate's bound, and a preset
    // more here is three rows more in every pull request's gate. The two
    // binaries build a preset's rows by one body (`common/preset.rs`).
    for &name in PRESETS.iter().filter(|&&name| name != "bucket") {
        preset::rows(&mut group, name);
    }
    // The least-load decision with one dispatch credit per row in the tally,
    // as between two reports under load: every decision reads and ages each
    // reporting row's entry. The credits date after every sample instant, so
    // no decision releases them.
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
    // The all-vetoed rule's own path: every row over its thresholds, so the
    // profile's filters leave nobody, run once more with the overload veto
    // lifted, and the decision steers to the fewest requests in flight.
    //
    // The ids stand only on an engine that steers such a pool. The bench
    // gate builds its base side from the base's engine and these sources;
    // an engine without the rule sheds the pool, and a shed is no base to
    // time a steer against. That side lists no such id, and the gate reads
    // an id with no base as new.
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

/// A model name of an ordinary length; every other cell's name is one byte.
/// Both keyed cells carry its fingerprint, as a host that keeps its models
/// does, so neither reads the name's bytes. A host that carries none pays a
/// pass over the name at each keyed decision, which no cell here times.
const KEYED_MODEL: &str = "acme/assistant-large-instruct-v2";

/// A keyed request under the manual preset's sessions rule, at 8 candidates.
/// The hit decides for one key on the pin its dispatch wrote. The miss
/// decides for 64 keys in turn under an idle time and a sweep of one second,
/// the clock 40 ms on at each decision, so a key is past its end by its next
/// turn: the rule's assignment places it and the table records the claim. A
/// host's pass walks this table, and none is part of the cell. Both
/// carry the model's fingerprint, as a host that keeps its models does.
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
        .bindings
        .first_mut()
        .and_then(|binding| binding.sessions.as_mut())
        .expect("the preset's sessions rule");
    rule.ttl_s = 1;
    rule.sweep_s = 1;
    let engine = spec.validate().expect("the preset validates");
    // A host's own pass sweeps this table from here on: no read walks it.
    engine.sessions().sweep_due(0);
    // The clock runs on over the whole cell, the warm-up included: a turn
    // that began again at its first instant would find every key pinned.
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

/// A full document of this build's stages, the size of the largest
/// acceptance-corpus item, less its pair binding: the view, two index
/// entries, three profiles, the plan rules and the binding of every other
/// model with its overload default. [`spec_document`] adds the pair's.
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

/// [`SPEC_DOCUMENT`] with a pair binding ahead of its own, as this build
/// writes one: the pair preset's binding for the models under `pd/`, over
/// the document's own `prefill` and `decode` profiles. The two sides of
/// the pull-request gate may read other layouts of a pair's binding, and
/// each side times the document in its own.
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
