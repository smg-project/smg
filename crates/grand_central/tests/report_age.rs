//! Report age at the decision, across the load readers.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::{
    fs,
    path::{Path, PathBuf},
};

use smg_grand_central::{
    document::{PolicySpec, SpecError, API_VERSION},
    engine::{
        AffinityFacts, AffinityHolder, AffinityRows, Candidate, Constraints, Decision, Engine,
        LoadRow, PairPools, Phase, PoolFacts, RequestFacts, ScoreFront, Scratch, Target, WorkerId,
    },
    stages::Lifecycle,
    tracking::{Lease, Membership, Side},
};

const LIMIT_MS: u64 = 27;
const MAX_LIMIT_MS: u64 = 3_599_999;
const NOW: u64 = 1_000_000;
const EDGE: u64 = NOW - LIMIT_MS * 1_000;

fn document(stages: &str) -> PolicySpec {
    serde_json::from_str(&format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"score":[{stages}],"pick":"best"}}}}}}"#
    ))
    .expect("a policy document")
}

fn policy(stages: &str, limit: Option<u64>) -> Engine {
    let mut spec = document(stages);
    spec.view.max_report_age_ms = limit;
    spec.validate().expect("a valid policy")
}

fn candidate(position: u32, sample: u64) -> Candidate {
    let mut row = Candidate::default();
    row.position = position;
    row.id = WorkerId(u64::from(position) + 1);
    row.health.healthy = true;
    row.load_sampled_at_micros = sample;
    row.load = Some({
        let mut load = LoadRow::default();
        load.running = position + 1;
        load.live_rate = 1_000;
        load.resident_tokens = 320 * (position + 1);
        load.resident_counted = true;
        load
    });
    row
}

fn scores(policy: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<f32> {
    let kept: Vec<u32> = rows.iter().map(|row| row.position).collect();
    let mut out = vec![0.0; rows.len()];
    policy.profiles()[0].scorers[0]
        .scorer
        .score(facts, rows, &kept, &mut out);
    out
}

fn request() -> RequestFacts<'static> {
    let mut facts = RequestFacts::default();
    facts.now_micros = NOW;
    facts.block_hashes = &[0; 16];
    facts.block_size = 16;
    facts.prompt_tokens = 256;
    facts
}

#[test]
fn the_report_age_limit_is_optional_and_validated_by_name() {
    let base = document(r#""least-load""#);
    assert_eq!(base.view.max_report_age_ms, None);
    let printed = serde_json::to_value(&base).expect("JSON");
    assert!(printed.get("view").is_none());
    let mut with_view = base.clone();
    with_view.view.block_size = Some(16);
    let view = serde_json::to_value(&with_view).expect("JSON");
    assert!(view["view"].get("max_report_age_ms").is_none());
    for name in smg_grand_central::document::PRESETS {
        assert_eq!(
            PolicySpec::preset(name)
                .expect("a preset")
                .view
                .max_report_age_ms,
            None
        );
    }
    let mut written = printed;
    for bound in [0, MAX_LIMIT_MS + 1, 1, MAX_LIMIT_MS] {
        written["view"] = serde_json::json!({ "max_report_age_ms": bound });
        let spec: PolicySpec = serde_json::from_value(written.clone()).expect("a numerical limit");
        assert_eq!(spec.view.max_report_age_ms, Some(bound));
        if bound == 0 || bound > MAX_LIMIT_MS {
            let error = spec.validate().expect_err("an out-of-range limit");
            assert!(
                matches!(&error, SpecError::BadField { value, .. } if value == &bound.to_string())
            );
            assert_eq!(error.field_path(), "view.max_report_age_ms");
        } else {
            spec.validate().expect("an in-range limit");
            assert_eq!(
                serde_json::to_value(&spec).expect("JSON")["view"]["max_report_age_ms"],
                bound
            );
            assert_ne!(
                spec.digest().expect("the configured digest"),
                base.digest().expect("the bare digest")
            );
        }
    }
}

#[test]
fn least_load_uses_the_decision_instant_and_keeps_the_exact_limit() {
    let stages = r#""least-load""#;
    let (limited, bare) = (policy(stages, Some(LIMIT_MS)), policy(stages, None));
    let mut rows = [candidate(0, EDGE), candidate(1, NOW), candidate(2, NOW)];
    let mut load = LoadRow::default();
    load.running = 17;
    load.live_rate = 400_000;
    load.report_age_ms = u32::MAX;
    rows[0].load = Some(load);
    rows[1].load = rows[1].load.map(|row| {
        let mut load_row = row;
        load_row.running = 7;
        load_row.live_rate = 0;
        load_row
    });
    let reported = scores(&bare, &request(), &rows);
    assert_eq!(scores(&limited, &request(), &rows), reported);

    rows[0].load_sampled_at_micros -= 1;
    assert_eq!(scores(&bare, &request(), &rows), reported);
    let stale = scores(&limited, &request(), &rows);
    assert_ne!(stale, reported);
    rows[0].load = None;
    assert_eq!(stale, scores(&bare, &request(), &rows));

    let steep = policy(
        r#"{"least-load":{"kv_pressure_weight":1e38}}"#,
        Some(LIMIT_MS),
    );
    let missing = scores(&steep, &request(), &rows);
    // This pressure would overflow the cost of a reported row. It has
    // no effect on a row already marked as unreported.
    let mut load = LoadRow::default();
    load.active_kv_permille = 999;
    rows[0].load = Some(load);
    assert_eq!(scores(&steep, &request(), &rows), missing);

    rows[0] = candidate(0, 0);
    let mut near_origin = request();
    near_origin.now_micros = 1;
    assert_eq!(
        scores(&limited, &near_origin, &rows),
        scores(&bare, &near_origin, &rows),
    );
}

#[test]
fn least_load_asks_for_the_whole_pool_when_the_front_has_a_stale_report() {
    let engine = policy(r#""least-load""#, Some(LIMIT_MS));
    let stage = &engine.profiles()[0].scorers[0].scorer;
    let mut rows = [candidate(0, EDGE - 1), candidate(1, NOW), candidate(2, NOW)];
    rows[1].load = rows[1].load.map(|row| {
        let mut load = row;
        load.live_rate = 0;
        load
    });
    let mut out = [0.0; 2];
    let kept = [0, 1, 2];
    assert_eq!(
        stage
            .score_front(&request(), &rows, &kept, &[0, 1], &mut out)
            .1,
        ScoreFront::Whole
    );
    let with_stale = stage.score_front(&request(), &rows, &kept, &[1, 2], &mut out);
    let scores = out;
    rows[0].load = None;
    assert_eq!(
        stage.score_front(&request(), &rows, &kept, &[1, 2], &mut out),
        with_stale
    );
    assert_eq!(out, scores);
}

#[test]
fn resident_work_scores_stale_reports_as_unreported() {
    let stages = r#"{"resident-work":{"request_tokens":80}}"#;
    let (limited, bare) = (policy(stages, Some(LIMIT_MS)), policy(stages, None));
    let mut rows = [candidate(0, EDGE - 1), candidate(1, NOW)];
    rows[0].in_flight = 1;
    let reported = scores(&bare, &request(), &rows);
    let stale = scores(&limited, &request(), &rows);
    rows[0].load = None;
    assert_ne!(stale, reported);
    assert_eq!(stale, scores(&bare, &request(), &rows));
}

fn hot_pool() -> [Candidate; 3] {
    let mut rows = [candidate(0, EDGE - 1), candidate(1, NOW), candidate(2, NOW)];
    rows[0].load = rows[0].load.map(|row| {
        let mut load = row;
        load.active_kv_permille = 950;
        load
    });
    rows
}

#[test]
fn prefix_affinity_ignores_stale_reports_in_the_kv_gate() {
    let stages = r#""prefix-affinity",{"kv-pressure":{"ceiling":0.8}}"#;
    let (limited, bare) = (policy(stages, Some(LIMIT_MS)), policy(stages, None));
    let mut rows = hot_pool();
    let affinity = [
        {
            let mut affinity_facts = AffinityFacts::default();
            affinity_facts.overlap_blocks = 8;
            affinity_facts
        },
        AffinityFacts::default(),
        AffinityFacts::default(),
    ];
    let mut facts = request();
    facts.affinity = &affinity;
    assert_eq!(scores(&bare, &facts, &rows), [1.0; 3]);
    let stale = scores(&limited, &facts, &rows);
    assert_eq!(stale, [1.0, 0.5, 0.5]);
    let kept = [0, 1, 2];
    let mut front = [0.0; 3];
    let stage = &limited.profiles()[0].scorers[0].scorer;
    assert_eq!(
        stage.score_front(&facts, &rows, &kept, &kept, &mut front).1,
        ScoreFront::At(1)
    );
    assert_eq!(front, stale.as_slice());
    let holders = [{
        let mut holder = AffinityHolder::default();
        holder.row = 0;
        holder.overlap_blocks = 8;
        holder.predicted_blocks = 0;
        holder
    }];
    let mut named = facts;
    named.named = Some({
        let mut affinity_rows = AffinityRows::default();
        affinity_rows.holders = &holders;
        affinity_rows
    });
    named.affinity = &[];
    // Named, the one holder among three rows is said as by the column.
    assert_eq!(
        stage.score_front(&named, &rows, &kept, &kept, &mut front).1,
        ScoreFront::At(1)
    );
    assert_eq!(front, stale.as_slice());
    rows[0].load = None;
    assert_eq!(stale, scores(&bare, &facts, &rows));
}

#[test]
fn the_warmup_slice_ignores_stale_reports_in_the_kv_gate() {
    let stages = r#"{"warmup-slice":{"share":1.0,"blocks":8}},{"kv-pressure":{"ceiling":0.8}}"#;
    let (limited, bare) = (policy(stages, Some(LIMIT_MS)), policy(stages, None));
    let mut rows = hot_pool();
    let mut mature = AffinityFacts::default();
    mature.admitted_age_ms = u32::MAX;
    mature.indexed_blocks = 64;
    mature.indexed_growth = 64;
    let affinity = [mature, mature, AffinityFacts::default()];
    let mut facts = request();
    facts.affinity = &affinity;
    assert_eq!(scores(&bare, &facts, &rows), [1.0; 3]);
    let stale = scores(&limited, &facts, &rows);
    assert_eq!(stale, [0.0, 0.0, 1.0]);
    let kept = [0, 1, 2];
    let mut front = [0.0; 3];
    let stage = &limited.profiles()[0].scorers[0].scorer;
    assert_eq!(
        stage.score_front(&facts, &rows, &kept, &kept, &mut front).1,
        ScoreFront::At(1)
    );
    assert_eq!(front, stale.as_slice());
    rows[0].load = None;
    assert_eq!(stale, scores(&bare, &facts, &rows));
    assert!(limited.warm_up_rule_for("", Phase::Single).is_some());
}

#[test]
fn a_report_age_limit_preserves_the_built_in_scorers_refusal_flags() {
    for stage in [
        r#""least-load""#,
        r#"{"resident-work":{"request_tokens":63}}"#,
        r#"{"least-cost":{"terms":{"candidate.in_flight":3}}}"#,
        r#""prefix-affinity""#,
        r#""warmup-slice""#,
    ] {
        let bare = policy(stage, None);
        let limited = policy(stage, Some(41));
        assert_eq!(
            limited.profiles()[0].scorers[0].scorer.refuses_by_reports(),
            bare.profiles()[0].scorers[0].scorer.refuses_by_reports(),
            "{stage}"
        );
    }
}

#[test]
fn a_report_age_limit_keeps_dispatch_credit_until_membership_removes_it() {
    let engine = policy(r#""least-load""#, Some(LIMIT_MS));
    assert!(engine.needs().loads);
    let rows = [candidate(0, EDGE), candidate(1, EDGE)];
    let mut lease = Lease::default();
    lease.issued_micros = EDGE + 1;
    lease.tokens = 9_000;
    let mut target = Target::default();
    target.id = rows[0].id;
    assert_eq!(scores(&engine, &request(), &rows), [1.0, 0.0]);
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(scores(&engine, &request(), &rows), [0.0, 1.0]);
    engine.on_membership(&Membership::Removed(rows[0].id));
    assert_eq!(scores(&engine, &request(), &rows), [1.0, 0.0]);
}

#[test]
fn a_stale_report_behind_the_front_sends_the_pool_through_whole_scoring() {
    let stages = r#"{"prefix-affinity":{"weight":4.0}},"least-load""#;
    let (limited, bare) = (policy(stages, Some(LIMIT_MS)), policy(stages, None));
    let mut rows: Vec<_> = (0..16).map(|i| candidate(i, EDGE)).collect();
    let mut column = [AffinityFacts::default(); 16];
    for entry in &mut column[..4] {
        entry.overlap_blocks = 8;
    }
    let mut facts = request();
    facts.affinity = &column;
    let decide = |policy: &Engine, rows: &[Candidate], reported| {
        let mut pool = PoolFacts::default();
        pool.reported = reported;
        policy.decide(
            &facts,
            &pool,
            rows,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    let by_rank = decide(&bare, &rows, true);
    assert_ne!(by_rank, decide(&bare, &rows, false));
    assert_eq!(by_rank, decide(&limited, &rows, true));
    rows[15].load_sampled_at_micros -= 1;
    rows[15].in_flight = 48;
    let stale = decide(&limited, &rows, true);
    rows[15].load = None;
    assert_eq!(stale, decide(&bare, &rows, false));
}

#[test]
fn both_sides_of_a_pair_use_the_report_age_limit() {
    let mut spec = PolicySpec::pair_presets("least_load", "least_load").expect("two presets");
    spec.view.max_report_age_ms = Some(LIMIT_MS);
    let engine = spec.validate().expect("the pair policy");
    let side = |base, role| {
        let mut stale = candidate(0, EDGE - 1);
        stale.in_flight = 1;
        let mut rows = [stale, candidate(1, NOW)];
        for row in &mut rows {
            row.id.0 += base;
            row.role = role;
            row.pair_class = 1;
            row.has_capacity = true;
            row.has_room = true;
        }
        rows
    };
    let (prefills, decodes) = (
        side(0, smg_grand_central::engine::Role::Prefill),
        side(2, smg_grand_central::engine::Role::Decode),
    );
    let cx = Constraints::default();
    let decide = |engine: &Engine| {
        let mut pools = PairPools::default();
        pools.prefills = &prefills;
        pools.decodes = &decodes;
        let Decision::Pick(pick) = engine.decide_pair(
            &request(),
            &PoolFacts::default(),
            pools,
            &cx,
            &cx,
            &mut Scratch::new(),
        ) else {
            panic!("a pair was available");
        };
        let first = pick.targets.iter().next().expect("the first pair");
        (first.id, first.pair.expect("a decode").decode_id)
    };
    assert_eq!(decide(&engine), (prefills[1].id, decodes[1].id));
    spec.view.max_report_age_ms = None;
    assert_eq!(
        decide(&spec.validate().expect("the bare pair policy")),
        (prefills[0].id, decodes[0].id)
    );
}

/// The Rust files under `folder` that name the age a row states of its
/// report, each by its path. A longer name that ends in the field's is no
/// naming of it: `max_report_age_ms` is the view's limit.
fn names_the_report_age(folder: &Path, named: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(folder).expect("a folder of the crate's source");
    for entry in entries {
        let path = entry.expect("an entry of the folder").path();
        if path.is_dir() {
            names_the_report_age(&path, named);
        } else if path.extension().is_some_and(|kind| kind == "rs") {
            let text = fs::read_to_string(&path).expect("a source file");
            let names = text.match_indices("report_age_ms").any(|(at, _)| {
                let before = at.checked_sub(1).and_then(|at| text.as_bytes().get(at));
                before != Some(&b'_')
            });
            if names {
                named.push(path);
            }
        }
    }
}

/// No stock stage and no stock policy names the age a row states of its
/// report (`LoadRow::report_age_ms`): each judges a report by its sample's
/// instant. The age is stamped for the readers outside them: a plugin's
/// view and a stage of a host's own. A stock stage that begins to read the
/// field fails here first, so the engine's rule on the rows it stamps is
/// read again with it.
#[test]
fn no_stock_stage_or_policy_names_a_rows_report_age() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut named = Vec::new();
    for folder in ["stages", "policies"] {
        names_the_report_age(&source.join(folder), &mut named);
    }
    assert_eq!(named, Vec::<PathBuf>::new(), "a stock stage names the age");

    // The walk finds a naming where one stands: a plugin's view reads the age.
    let mut read = Vec::new();
    names_the_report_age(&source.join("plugins"), &mut read);
    assert!(
        read.iter().any(|path| path.ends_with("wasm/view.rs")),
        "the walk finds the view that reads the age"
    );
}

/// The spill gate accepts the exact view limit and never uses a report
/// beyond six seconds even if the view permits it.
#[test]
fn spill_honors_the_shorter_of_the_view_limit_and_six_seconds() {
    let mut facts = request();
    facts.now_micros = 10_000_000;
    let mut affinity = [AffinityFacts::default(); 2];
    affinity[0].overlap_blocks = 8;
    facts.affinity = &affinity;
    for (age, limit) in [(LIMIT_MS, Some(LIMIT_MS)), (6000, None), (6000, Some(9000))] {
        let engine = policy(r#""prefix-affinity""#, limit);
        let mut rows = [
            candidate(0, facts.now_micros - age * 1000),
            candidate(1, facts.now_micros),
        ];
        rows[0].load.as_mut().expect("report").running = 48;
        assert_eq!(scores(&engine, &facts, &rows), [0.0, 0.5]);
        rows[0].load_sampled_at_micros -= 1;
        assert_eq!(scores(&engine, &facts, &rows), [1.0, 0.5]);
    }
}

/// A hand-built row can carry a fresh subset across engines. The consuming
/// engine must never use the producer's more permissive age limit.
#[cfg(feature = "in-process")]
#[test]
fn a_projected_queue_requires_the_scoring_window() {
    use std::time::{Duration, Instant};

    use smg_grand_central::engine::{DecisionClock, Live};
    use smg_worker::load::state::{one_rank_load, LoadSnapshot};

    let normal = policy(r#""prefix-affinity""#, None);
    let strict = policy(r#""prefix-affinity""#, Some(500));
    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker = smg_worker::test_support::ready_worker("http://example:8000", "model");
    let mut report = one_rank_load(0, 0.1, 1000.0);
    report.dp_rank_count = 2;
    report.loads[0].sampled_at = Some(now - Duration::from_secs(7));
    let mut busy = report.loads[0].clone();
    busy.dp_rank = 1;
    busy.num_waiting_uncached_tokens = 2048;
    busy.sampled_at = Some(now - Duration::from_secs(1));
    report.loads.push(busy);
    let snapshot = LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), report)]);
    let mut facts = request();
    facts.now_micros = clock.micros(now);
    let mut affinity = [AffinityFacts::default(); 2];
    affinity[0].overlap_blocks = 8;
    facts.affinity = &affinity;
    let mut rows = [
        candidate(0, facts.now_micros),
        candidate(1, facts.now_micros),
    ];
    Live::at(&normal, &clock, now, Some(&snapshot), None).set_load_report(&mut rows[0], &worker);
    assert_eq!(scores(&normal, &facts, &rows), [0.0, 0.5]);
    assert_eq!(scores(&strict, &facts, &rows), [1.0, 0.5]);
    Live::at(&strict, &clock, now, Some(&snapshot), None).set_load_report(&mut rows[0], &worker);
    assert_eq!(scores(&strict, &facts, &rows), [1.0, 0.5]);
}

/// The external host API preserves measured work for wait scoring while
/// counting depth-only workers separately for spill.
#[cfg(feature = "in-process")]
#[test]
fn mixed_rollups_spill_without_changing_the_measured_queue() {
    use std::time::Instant;

    use smg_grand_central::engine::{DecisionClock, Live};
    use smg_worker::load::state::{one_rank_load, LoadSnapshot};

    let engine = policy(r#""prefix-affinity""#, None);
    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker = smg_worker::test_support::ready_worker("http://example:8000", "model");
    let set = |row: &mut Candidate, report| {
        let snapshot = LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), report)]);
        Live::at(&engine, &clock, now, Some(&snapshot), None).set_load_report(row, &worker);
    };
    let mut facts = request();
    facts.now_micros = clock.micros(now);
    let mut affinity = [AffinityFacts::default(); 2];
    affinity[0].overlap_blocks = 8;
    facts.affinity = &affinity;
    let mut rows = [
        candidate(0, facts.now_micros),
        candidate(1, facts.now_micros),
    ];
    let mut report = one_rank_load(400, 0.1, 1000.0);
    report.loads[0].worker = Some("a".to_owned());
    let mut depth = report.loads[0].clone();
    depth.num_waiting_reqs = 2;
    depth.num_waiting_uncached_tokens = 0;
    report.loads.push(depth);
    set(&mut rows[0], report.clone());
    assert_eq!(scores(&engine, &facts, &rows), [1.0, 0.5]);
    report.loads[1].worker = Some("b".to_owned());
    set(&mut rows[0], report.clone());
    assert_eq!(rows[0].load.expect("report").waiting_uncached_tokens, 400);
    assert_eq!(scores(&engine, &facts, &rows), [0.0, 0.5]);
    report.loads.clear();
    set(&mut rows[0], report);
    assert!(rows[0].load.is_none());
    assert_eq!(rows[0].load_sampled_at_micros, 0);
    assert_eq!(scores(&engine, &facts, &rows), [1.0, 0.5]);
}

/// A measured queue near u32::MAX must leave room for a second
/// downstream worker's depth-only queue when comparing a short hit.
#[cfg(feature = "in-process")]
#[test]
fn rollup_backlog_preserves_the_gap_past_u32() {
    use std::time::Instant;

    use smg_grand_central::engine::{DecisionClock, Live};
    use smg_worker::load::state::{one_rank_load, LoadSnapshot};

    let engine = policy(r#""prefix-affinity""#, None);
    let clock = DecisionClock::new();
    let now = Instant::now();
    let worker = smg_worker::test_support::ready_worker("http://example:8000", "model");
    let set = |row: &mut Candidate, report| {
        let snapshot = LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), report)]);
        Live::at(&engine, &clock, now, Some(&snapshot), None).set_load_report(row, &worker);
    };
    let mut facts = request();
    facts.now_micros = clock.micros(now);
    let mut affinity = [AffinityFacts::default(); 2];
    affinity[0].overlap_blocks = 8;
    facts.affinity = &affinity;
    let mut rows = [
        candidate(0, facts.now_micros),
        candidate(1, facts.now_micros),
    ];
    let mut report = one_rank_load(i32::MAX, 0.1, 1000.0);
    report.dp_rank_count = 2;
    report.loads[0].num_waiting_reqs = 16_384;
    let mut next = report.loads[0].clone();
    next.dp_rank = 1;
    next.num_waiting_uncached_tokens -= 511;
    report.loads.push(next);
    set(&mut rows[1], report.clone());
    for rank in &mut report.loads {
        rank.worker = Some("measured".to_owned());
    }
    let mut depth = report.loads[0].clone();
    depth.worker = Some("depth".to_owned());
    depth.num_running_reqs = 0;
    depth.num_waiting_uncached_tokens = 0;
    report.loads.push(depth);
    for (waiting, expected) in [(1, 1.0), (2, 0.0)] {
        report.loads[2].num_waiting_reqs = waiting;
        set(&mut rows[0], report.clone());
        assert_eq!(scores(&engine, &facts, &rows), [expected, 0.5]);
    }
}

/// One engine's measured row sums signed counters and narrows to u32.
/// Spill compares the nonnegative work of its ranks before narrowing.
#[cfg(feature = "in-process")]
#[test]
fn single_engine_spill_survives_rank_cancellation_and_row_saturation() {
    use std::time::Instant;

    use smg_grand_central::engine::{DecisionClock, Live};
    use smg_worker::load::state::{one_rank_load, LoadSnapshot};

    let engine = policy(r#""prefix-affinity""#, None);
    let clock = DecisionClock::new();
    let now = Instant::now();
    let mut facts = request();
    facts.now_micros = clock.micros(now);
    let mut affinity = [AffinityFacts::default(); 2];
    affinity[0].overlap_blocks = 8;
    facts.affinity = &affinity;
    let worker = smg_worker::test_support::ready_worker("http://example:8000", "model");
    let row = |position, [first, second, third]: [i32; 3]| {
        let mut report = one_rank_load(first, 0.1, 1000.0);
        report.sampled_at = Some(now);
        report.dp_rank_count = 3;
        for (rank, tokens) in [(1, second), (2, third)] {
            let mut next = report.loads[0].clone();
            next.dp_rank = rank;
            next.num_waiting_uncached_tokens = tokens;
            report.loads.push(next);
        }
        let snapshot = LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), report)]);
        let mut row = candidate(position, facts.now_micros);
        Live::at(&engine, &clock, now, Some(&snapshot), None).set_load_report(&mut row, &worker);
        row
    };

    // Both rows look identical. Only a gap strictly above one prefill spills.
    let max = i32::MAX;
    for (gap, expected) in [(1024, 0), (1025, 1)] {
        for (holder, peer, measured) in [
            ([gap, -gap, 0], [0; 3], 0),
            ([max, max, 2 + gap], [max, max, 2], u32::MAX),
        ] {
            let rows = [row(0, holder), row(1, peer)];
            for candidate in &rows {
                let load = candidate.load.expect("report");
                assert_eq!(load.waiting_uncached_tokens, measured);
            }
            let Decision::Pick(pick) = engine.decide(
                &facts,
                &PoolFacts::default(),
                &rows,
                &Constraints::default(),
                &mut Scratch::new(),
            ) else {
                panic!("both workers were available");
            };
            assert_eq!(
                pick.targets.first().expect("a target").position,
                expected,
                "holder {holder:?}, peer {peer:?}"
            );
        }
    }
}
