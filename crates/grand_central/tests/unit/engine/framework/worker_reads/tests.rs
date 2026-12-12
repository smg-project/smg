//! Compare the rows with placement over worker lists, including draws and labelled picks.

#![cfg(feature = "in-process")]

use std::cell::Cell;

use smg_worker::{test_support::ready_worker, worker::WorkerStatus};

use super::{
    super::{DecisionScope, Picker, Scorer, TieBand},
    *,
};
use crate::{
    document::spec::{
        AppliedSpec, Assignment, PolicySpec, ShadowSpec, MANUAL_SESSION_HEADER, PRESETS,
    },
    engine::{
        decision::Targets,
        records::RECORDS_WRITTEN,
        view::{Candidate, Constraints, Health, Identity, PoolFacts, RequestFacts, WorkerId},
        EncodeItems, EncodeLists, EncoderFacts, HeaderRead, InProcess, PairAdmission, PairLists,
        PartnerClasses, PlaceRequest, PublishedList, Scratch, WorkerLists,
    },
    stages::{Lifecycle, StageRegistry},
    store::EncodeHandoff,
};

/// Like a plugin stage, this scorer keeps every default about the cost of a decision.
#[derive(Debug)]
struct TeamScorer;

impl Lifecycle for TeamScorer {}

impl Scorer for TeamScorer {
    fn name(&self) -> &'static str {
        "team-scorer"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.5);
        TieBand::NORMALIZED
    }
}

/// The scope needs all workers even though the scorer reads one at a time.
#[derive(Debug)]
struct ScopedScorer;

impl Lifecycle for ScopedScorer {}

impl DecisionScope for ScopedScorer {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl Scorer for ScopedScorer {
    fn name(&self) -> &'static str {
        "scoped-scorer"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.5);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

#[derive(Debug)]
struct OwnDraw;

impl Lifecycle for OwnDraw {}

impl Picker for OwnDraw {
    fn name(&self) -> &'static str {
        "own-draw"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }

    fn draws_first(&self) -> bool {
        true
    }
}

fn engine_of(document: &str) -> Engine {
    let mut catalog = StageRegistry::builtin().holding_labels();
    catalog
        .scorer("team-scorer", || Box::new(TeamScorer))
        .expect("a free name")
        .scorer("scoped-scorer", || Box::new(ScopedScorer))
        .expect("a free name")
        .picker("own-draw", || Box::new(OwnDraw))
        .expect("a free name");
    let document: PolicySpec = serde_json::from_str(document).expect("a spec");
    document
        .validate_in(&catalog, &[])
        .expect("the spec validates")
}

fn engine_under(profile: &str) -> Engine {
    engine_of(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"mine":{profile}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"mine"}}]}}"#
    ))
}

fn rows(engine: &Engine) -> Vec<String> {
    let said = engine.worker_reads().to_string();
    said.lines().map(str::to_owned).collect()
}

fn workers(side: &str, count: usize) -> PublishedList {
    let ready = |at| ready_worker(&format!("http://{side}-{at}:8000"), "model-a");
    PublishedList::new((0..count).map(ready).collect())
}

fn host(document: &PolicySpec) -> &'static InProcess {
    let stages = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(document, &stages, &[]).expect("the spec validates");
    Box::leak(Box::new(InProcess::new(spec)))
}

#[track_caller]
fn single_records(
    engine: &'static InProcess,
    profile: &str,
    size: usize,
    headers: &dyn HeaderRead,
    tokens: &[u32],
) -> u32 {
    let list = workers("single", size);
    let mut request = PlaceRequest::of("model-a", WorkerLists::Single(list.lent()));
    request.prompt.tokens = Some(tokens);
    request.headers = headers;
    RECORDS_WRITTEN.set(0);
    let placement = engine.place(&request).expect("a single placement");
    assert_eq!(placement.profile, profile);
    RECORDS_WRITTEN.get()
}

fn reported(engine: &InProcess, profile: &str, place: &str) -> String {
    read_row(&engine.spec().worker_reads(), profile, place)
}

#[test]
fn a_shadow_reads_the_whole_list_before_either_profile_runs() {
    for name in [
        "power_of_two",
        "cache_aware",
        "round_robin",
        "consistent_hashing",
    ] {
        let mut document = PolicySpec::preset(name).expect("the live preset");
        let other = PolicySpec::preset("random").expect("the shadow preset");
        document.profiles.extend(other.profiles);
        document.bindings[0].shadow = Some(ShadowSpec::Profile("random".into()));
        let engine = host(&document);
        let row = reported(engine, name, "single");
        assert_eq!(single_records(engine, name, 32, &(), &[7; 8]), 32, "{name}");
        assert!(
            row.starts_with("every worker.") && row.contains("shadow"),
            "{row}"
        );
    }
}

#[test]
fn a_request_match_shares_its_models_shadow_records_with_the_fallback() {
    let mut document = PolicySpec::preset("power_of_two").expect("the preset");
    let shadow = PolicySpec::preset("random").expect("the shadow");
    document.profiles.extend(shadow.profiles);
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = Some(serde_json::from_str(r#"{"min":8}"#).expect("a size"));
    long.profile = Some("long".into());
    let two = document.profiles["power_of_two"].clone();
    document.profiles.insert("long".into(), two);
    document.bindings.insert(0, long);
    for at in [0, 1] {
        let mut shadowed = document.clone();
        shadowed.bindings[at].shadow = Some(ShadowSpec::Profile("random".into()));
        let engine = host(&shadowed);
        for (profile, tokens) in [("long", &[7; 8][..]), ("power_of_two", &[7; 7][..])] {
            let row = reported(engine, profile, "single");
            assert_eq!(
                single_records(engine, profile, 32, &(), tokens),
                32,
                "{profile}"
            );
            assert!(
                row.starts_with("every worker.") && row.contains("shadow"),
                "{row}"
            );
        }
    }
}

#[test]
fn a_pick_under_a_request_match_needs_a_document_that_can_pick_by_request() {
    let mut plain = PolicySpec::preset("round_robin").expect("the preset");
    let mut long = plain.bindings[0].clone();
    long.matcher.prompt_tokens = Some(serde_json::from_str(r#"{"min":8}"#).expect("a size"));
    long.profile = Some("long".into());
    plain
        .profiles
        .insert("long".into(), plain.profiles["round_robin"].clone());
    plain.bindings.insert(0, long);
    let mut shown = plain.clone();
    shown.view.headers.push("x-team".to_owned());
    let mut sampled = plain.clone();
    sampled.explain.sample = 1;
    for (pattern, written) in [("model-*", 2), ("other-*", 0)] {
        let mut partial = sampled.clone();
        pattern.clone_into(&mut partial.bindings[0].matcher.model);
        let engine = host(&partial);
        let row = reported(engine, "round_robin", "single");
        assert_eq!(
            single_records(engine, "round_robin", 2, &(), &[7; 7]),
            written,
            "{pattern}"
        );
        assert!(
            row.contains("model alone") && row.contains("earlier binding"),
            "{row}"
        );
    }
    let mut keyed = plain.clone();
    keyed.view.routing_key = PolicySpec::preset("consistent_hashing")
        .expect("the preset")
        .view
        .routing_key;
    let mut scored = plain.clone();
    let other = scored
        .profiles
        .get_mut("round_robin")
        .expect("the other profile");
    other.score.push("least-requests".into());
    other.pick = "best".into();
    let mut estimated = plain.clone();
    estimated.bindings[0].matcher.prompt_tokens = None;
    estimated.bindings[0].matcher.uncached_tokens =
        Some(serde_json::from_str(r#"{"min":8}"#).expect("a size"));
    for (document, picked) in [
        (plain, true),
        (sampled, false),
        (shown, false),
        (keyed, false),
        (scored, false),
        (estimated, false),
    ] {
        let engine = host(&document);
        for (profile, tokens) in [("long", &[7; 8][..]), ("round_robin", &[7; 7][..])] {
            let row = reported(engine, profile, "single");
            let records = single_records(engine, profile, 2, &(), tokens);
            assert_eq!(records, if picked { 0 } else { 2 }, "{profile}: {row}");
            assert_eq!(row.starts_with("one pick"), picked, "{profile}: {row}");
        }
    }
}

#[test]
fn a_draw_says_when_a_ready_list_can_be_smaller_than_sixteen() {
    let stock = PolicySpec::preset("power_of_two").expect("the preset");
    let mut sampled = stock.clone();
    sampled.explain.sample = 1;
    let mut mixed = stock.clone();
    let mut other = PolicySpec::preset("least_load").expect("the other preset");
    other.bindings[0].matcher.model = "model-b".into();
    mixed.profiles.extend(other.profiles);
    mixed.bindings.insert(0, other.bindings.remove(0));
    for (document, from, early, expected) in [
        (stock, 8, true, [2, 2, 2, 2]),
        (sampled, 8, false, [7, 2, 2, 2]),
        (mixed, 16, false, [7, 8, 15, 2]),
    ] {
        let engine = host(&document);
        let row = reported(engine, "power_of_two", "single");
        assert_eq!(
            [7, 8, 15, 16].map(|size| single_records(engine, "power_of_two", size, &(), &[])),
            expected,
            "{row}"
        );
        assert!(
            row.contains(&format!("in a list of {from} workers")),
            "{row}"
        );
        assert_eq!(
            row.contains("ready") && row.contains("without ranks"),
            from == 8,
            "{row}"
        );
        assert_eq!(row.contains("from 2 ready workers"), early, "{row}");

        let list = workers("single", 8);
        list.workers()[0].set_status(WorkerStatus::NotReady);
        let request = PlaceRequest::of("model-a", WorkerLists::Single(list.lent()));
        RECORDS_WRITTEN.set(0);
        drop(engine.place(&request).expect("seven ready workers"));
        assert_eq!(RECORDS_WRITTEN.get(), 8, "{row}");
    }
}

#[test]
fn a_new_session_key_can_draw_only_the_turn_delegated_to_the_profile() {
    for (name, assignment, draws) in [
        ("power_of_two", Assignment::MinLoad, false),
        ("power_of_two", Assignment::Delegate, false),
        ("round_robin", Assignment::MinLoad, false),
        ("round_robin", Assignment::Delegate, true),
    ] {
        let mut document = PolicySpec::preset("manual").expect("the sessions rule");
        document.profiles = PolicySpec::preset(name).expect("the live preset").profiles;
        document.bindings[0].profile = Some(name.into());
        document.rule_mut(0).expect("a sessions rule").assignment = assignment;
        let engine = host(&document);
        let row = reported(engine, name, "single");
        assert!(single_records(engine, name, 32, &(), &[]) < 32, "{row}");
        let keyed = single_records(engine, name, 32, &[(MANUAL_SESSION_HEADER, "new")], &[]);
        assert_eq!(keyed < 32, draws, "{name}, {assignment:?}: {row}");
        assert!(row.contains("no session key"), "{row}");
        assert_eq!(
            row.contains("a new session key reads every worker"),
            !draws,
            "{row}"
        );
        assert_eq!(row.contains("list's turn"), draws, "{row}");
    }
}

fn reads(engine: &Engine, profile: &str, place: &str) -> String {
    read_row(&engine.worker_reads(), profile, place)
}

fn read_row(report: &WorkerReads, profile: &str, place: &str) -> String {
    let label = format!("- {profile}, {place}: ");
    let rows = report.to_string();
    let mut found = rows.lines().filter_map(|row| row.strip_prefix(&label));
    let said = found.next().map(str::to_owned);
    said.unwrap_or_else(|| panic!("no row of {profile} at {place} in {rows:#?}"))
}

fn pool_of(rows: u32) -> Vec<Candidate> {
    (0..rows)
        .map(|position| Candidate {
            position,
            id: WorkerId(100 + u64::from(position)),
            key: 100 + position,
            health: Health {
                healthy: true,
                ..Health::default()
            },
            in_flight: position % 5,
            ..Candidate::default()
        })
        .collect()
}

/// A draw announced before records are written lets the host write only the rows drawn.
fn told_its_draw(engine: &Engine, model: &str) -> bool {
    let facts = RequestFacts {
        model,
        seed: 7,
        ..RequestFacts::default()
    };
    let drawn = engine.drawn_for(&facts, &PoolFacts::default(), 64);
    drawn.is_some()
}

/// The host must learn of the draw before it writes the records for this plain request.
fn drew(engine: &Engine, model: &str) -> (bool, Option<u32>) {
    let facts = RequestFacts {
        model,
        seed: 7,
        ..RequestFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &PoolFacts::default(),
        &pool_of(64),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let trace = decision.trace();
    assert_eq!(told_its_draw(engine, model), trace.drew_first(), "{model}");
    (trace.drew_first(), trace.survivors.get())
}

/// The side that could draw on its own must name the side that prevents the pair's draws.
#[test]
fn a_pair_with_one_side_that_does_not_draw_reads_every_worker_on_both_sides() {
    let pair = |prefill: &str, decode: &str| {
        let document = PolicySpec::pair_presets(prefill, decode).expect("the pair presets");
        document.validate().expect("the presets validate")
    };
    let both = pair("power_of_two", "power_of_two");
    assert!(both.pairs_drawn());
    for side in ["prefill", "decode"] {
        assert_eq!(
            reads(&both, side, side),
            "the workers that the picker `power-of-two` draws, in lists of 8 workers or more: \
             its pair's other side draws too."
        );
    }

    let one = pair("power_of_two", "least_load");
    assert!(!one.pairs_drawn());
    assert_eq!(
        reads(&one, "prefill", "prefill"),
        "every worker of its side. A pair is decided by its sides' draws only where each \
         side's picker draws for every request, and its pair's decode side, under the profile \
         `decode`, does not."
    );
    assert_eq!(
        reads(&one, "decode", "decode"),
        "every worker of its side. The picker `best` takes the best scores of every worker \
         that the filters keep: it does not draw first. Each filter and scorer of the profile \
         reads a worker by that worker alone: under a picker that draws first, as \
         `power-of-two` does, its side can be decided by its picker's draw."
    );

    // Two different kinds of draw cannot decide one pair.
    let kinds = pair("random", "power_of_two");
    assert!(!kinds.pairs_drawn());
    let said = reads(&kinds, "prefill", "prefill");
    assert_eq!(
        said,
        "every worker of its side. A pair is decided by its sides' draws where both sides \
         pick of two, as `power-of-two` does, or both pick by `random` or `passthrough` with \
         no scorer, under stock filters alone."
    );
    assert_eq!(reads(&kinds, "decode", "decode"), said);
}

#[derive(Debug, Default)]
struct Open {
    prefills: Cell<u32>,
    decodes: Cell<u32>,
}

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        self.prefills.set(self.prefills.get() + 1);
        true
    }

    fn has_room(&self, _: usize) -> bool {
        self.decodes.set(self.decodes.get() + 1);
        true
    }
}

fn all_partners(size: u32) -> PartnerClasses {
    let all: Vec<u32> = (0..size).collect();
    PartnerClasses::number(size as usize, (0..size).map(|_| all.as_slice()))
}

#[test]
fn a_pair_reads_its_lists_as_the_engine_says_of_its_profiles() {
    let partners = all_partners(16);
    for (scorer, shadow, draws) in [
        ("least-requests", false, true),
        ("least-requests", true, false),
        ("consistent-hash", true, false),
        ("prefix-affinity", false, false),
        ("consistent-hash", false, false),
    ] {
        let two = "power_of_two";
        let mut document = PolicySpec::pair_presets(two, two).expect("the pair presets");
        document.bindings[0].matcher.model = "model-a".into();
        for profile in document.profiles.values_mut() {
            profile.score = vec![scorer.into()];
        }
        let mut other = PolicySpec::preset("round_robin").expect("the other preset");
        other.bindings[0].matcher.model = "model-b".into();
        if shadow {
            other
                .profiles
                .extend(PolicySpec::preset("random").expect("the shadow").profiles);
            other.bindings[0].shadow = Some(ShadowSpec::Profile("random".into()));
        }
        document.profiles.extend(other.profiles);
        document.bindings.extend(other.bindings);
        let engine = host(&document);
        let (prefill, decode) = (workers("p", 16), workers("d", 16));
        let open = Open::default();
        let pair = PairLists::of(prefill.lent(), decode.lent(), &partners, &open);
        let request = PlaceRequest::of("model-a", WorkerLists::Pair(pair));
        RECORDS_WRITTEN.set(0);
        drop(engine.place(&request).expect("a pair placement"));
        let per_side = if draws { 2 } else { 16 };
        assert_eq!(
            RECORDS_WRITTEN.get(),
            2 * per_side,
            "{scorer}, shadow {shadow}"
        );
        assert_eq!(open.prefills.get(), per_side, "{scorer}, shadow {shadow}");
        assert_eq!(open.decodes.get(), per_side, "{scorer}, shadow {shadow}");
        for side in ["prefill", "decode"] {
            let row = reported(engine, side, side);
            assert_eq!(
                row.starts_with("every worker of its side."),
                !draws,
                "{row}"
            );
            assert_eq!(
                row.contains("draws, in lists of 8 workers or more"),
                draws,
                "{row}"
            );
            assert_eq!(row.contains("shadow"), shadow, "{row}");
            assert!(!row.contains("routing key"), "{row}");
        }
    }
}

#[test]
fn encode_items_require_three_full_lists_even_when_the_pair_alone_draws() {
    let two = "power_of_two";
    let document = PolicySpec::epd_presets("consistent_hashing", two, two).expect("the presets");
    let engine = host(&document);
    let partners = all_partners(8);
    let open = Open::default();
    let prepared = EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::PreparedInput,
        references: false,
    };
    let encoders = [prepared; 4];
    let keys = ["a", "b", "c", "d", "e", "f", "g"].map(Identity::plain);
    for (items, records, runs) in [(0, 4, 0), (1, 20, 1), (7, 20, 4)] {
        let (prefill, decode, encode) = (workers("p", 8), workers("d", 8), workers("e", 4));
        let pair = PairLists::of(prefill.lent(), decode.lent(), &partners, &open);
        let lists = EncodeLists::of(pair, encode.lent(), &encoders, &[1; 8]);
        let mut request = PlaceRequest::of("model-a", WorkerLists::Encode(lists));
        request.encode = (items > 0).then_some(EncodeItems {
            keys: &keys[..items],
            ..EncodeItems::default()
        });
        RECORDS_WRITTEN.set(0);
        let placement = engine.place(&request).expect("an EPD placement");
        assert_eq!(RECORDS_WRITTEN.get(), records, "{items} items");
        assert_eq!(placement.encoders.workers().len(), runs, "{items} items");
    }
    for side in ["prefill", "decode"] {
        let row = reported(engine, side, side);
        assert!(row.contains("without encode items"), "{row}");
        assert!(
            row.contains("with encode items reads every worker of its side"),
            "{row}"
        );
    }
    let row = reported(engine, "encode", "encode");
    assert!(row.starts_with("every encoder"), "{row}");
    assert!(row.contains("first item of each chunk"), "{row}");
    assert!(!row.contains("each item of an encode request"), "{row}");
}

/// Random assignment alone can place the keyless request with one pick under this rule.
#[test]
fn a_picker_that_leaves_the_placement_to_its_rule_reads_every_worker_but_for_one_pick() {
    let document = PolicySpec::preset("manual").expect("a built-in preset");
    let mut by_load = serde_json::to_value(&document).expect("the preset in JSON");
    let engine = document.validate().expect("the preset validates");
    assert_eq!(
        reads(&engine, "manual", "single"),
        "one pick with no pass over every worker. This applies to requests with no session key. \
         A request with a new session key reads every worker under the binding's sessions rule."
    );
    assert_eq!(drew(&engine, "any"), (false, Some(64)));

    let rule = by_load["bindings"][0]["sessions"].as_str();
    let rule = rule.expect("a named rule").to_owned();
    by_load["sessions"][rule]["assignment"] = "min_load".into();
    let by_load: PolicySpec = serde_json::from_value(by_load).expect("a spec");
    let by_load = by_load.validate().expect("the spec validates");
    assert_eq!(
        reads(&by_load, "manual", "single"),
        "every worker. The picker `manual` leaves the placement to its binding's sessions \
         rule, whose assignment places a request among the workers that the filters keep."
    );
}

/// The host's scorer keeps the defaults that block a draw and require late reports.
const THREE: &str = r#"{"apiVersion":"smg.policy/v1","profiles":{
    "power_of_two":{"filter":["healthy","not-overloaded","not-tried"],
        "score":["least-load"],"pick":"power-of-two"},
    "light-and-idle":{"filter":["healthy","not-overloaded"],
        "score":["least-load","least-requests"],"pick":"best"},
    "with-team":{"filter":["healthy"],
        "score":["least-load",{"team-scorer":{"weight":2}}],"pick":"power-of-two"}},
    "bindings":[
    {"match":{"model":"two-*"},"profile":"power_of_two"},
    {"match":{"model":"idle-*"},"profile":"light-and-idle"},
    {"match":{"model":"*"},"profile":"with-team"}]}"#;

#[test]
fn a_row_says_what_a_request_reads_then_its_cause_and_what_would_spare_the_pass() {
    let engine = engine_of(THREE);
    let said = engine.worker_reads().to_string();
    let rows: Vec<&str> = said.lines().collect();
    assert_eq!(
        rows,
        [
            "- light-and-idle, single: every worker. The picker `best` takes the best scores \
             of every worker that the filters keep: it does not draw first. Each filter and \
             scorer of the profile reads a worker by that worker alone: under a picker that \
             draws first, as `power-of-two` does, a request reads only the workers drawn.",
            "- power_of_two, single: the workers that the picker `power-of-two` draws, in a \
             list of 16 workers or more: each filter and scorer of the profile reads a worker \
             by that worker alone.",
            "- with-team, single: every worker. The scorer `team-scorer` does not say that it \
             scores a worker from that worker alone (its `Scorer::row_wise` answers no, the \
             default). Once every filter and scorer of the profile says so, a request reads \
             only the workers that the picker `power-of-two` draws.",
            "- with-team, on a served controller: the controller applies its gateways' late \
             reports ahead of each decision. The scorer `team-scorer` does not say that it \
             refuses by nothing its gateways report (its `Scorer::refuses_by_reports` answers \
             yes, the default). Once every stage answers no, the controller skips that step.",
        ]
    );
    assert_eq!(drew(&engine, "two-1"), (true, None));
    assert_eq!(drew(&engine, "idle-1"), (false, Some(64)));
    assert_eq!(drew(&engine, "other"), (false, Some(64)));
    assert!(engine.refuses_by_reports("other", Phase::Single));
    assert!(!engine.refuses_by_reports("two-1", Phase::Single));
}

#[test]
fn each_presets_single_request_reads_as_listed() {
    const READS: [(&str, &str); 10] = [
        ("random", "one pick of the picker `random`, with no pass"),
        (
            "round_robin",
            "one pick of the picker `round-robin`, with no pass",
        ),
        (
            "passthrough",
            "one pick of the picker `passthrough`, with no pass",
        ),
        (
            "power_of_two",
            "the workers that the picker `power-of-two` draws, in a list of 8",
        ),
        (
            "least_load",
            "every worker. The picker `best` takes the best scores",
        ),
        (
            "consistent_hashing",
            "the worker that the hash ring names, for a request with a",
        ),
        (
            "prefix_hash",
            "every worker. The picker `best` takes the best scores",
        ),
        (
            "manual",
            "one pick with no pass over every worker. This applies to requests with no session key.",
        ),
        (
            "cache_aware",
            "the workers that the picker `best` draws and the workers that its",
        ),
        ("bucket", "one pick of the picker `best`, with no pass"),
    ];
    assert_eq!(READS.map(|(name, _)| name), PRESETS);
    for (name, first) in READS {
        let document = PolicySpec::preset(name).expect("a built-in preset");
        let engine = document.validate().expect("the preset validates");
        let said = reads(&engine, name, "single");
        assert!(said.starts_with(first), "{name}: {said}");
        // No built-in stage adds a controller row, and a single binding reports only one phase.
        let rows = rows(&engine);
        assert_eq!(rows.len(), 1, "{name}: {rows:#?}");
    }
    let document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let ring = document.validate().expect("the preset validates");
    assert_eq!(
        reads(&ring, "consistent_hashing", "single"),
        "the worker that the hash ring names, for a request with a routing key: the scorer \
         `consistent-hash` places it by itself, with no pass over every worker. A request with \
         no key takes one pick."
    );
}

#[test]
fn a_pass_names_the_stage_that_causes_it() {
    let said = |profile: &str| {
        let engine = engine_under(profile);
        (reads(&engine, "mine", "single"), drew(&engine, "any"))
    };
    let whole = (false, Some(64));

    let (row, read) = said(r#"{"score":["team-scorer"],"pick":"power-of-two"}"#);
    assert_eq!(
        row,
        "every worker. The scorer `team-scorer` does not say that it scores a worker from that \
         worker alone (its `Scorer::row_wise` answers no, the default). Once every filter and \
         scorer of the profile says so, a request reads only the workers that the picker \
         `power-of-two` draws."
    );
    assert_eq!(read, whole);

    // A picker change alone cannot help when the scorer needs the whole list.
    let (row, read) = said(r#"{"score":["team-scorer"],"pick":"best"}"#);
    assert_eq!(
        row,
        "every worker. The picker `best` takes the best scores of every worker that the \
         filters keep: it does not draw first. A picker that draws first would not spare the \
         pass either: the scorer `team-scorer` does not say that it scores a worker from that \
         worker alone (its `Scorer::row_wise` answers no, the default)."
    );
    assert_eq!(read, whole);

    // A scorer that weighs all holders needs them to join the draw.
    let decays = r#"{"prefix-affinity":{"decay":0.5}}"#;
    let (row, read) = said(&format!(r#"{{"score":[{decays}],"pick":"best"}}"#));
    assert_eq!(
        row,
        "every worker. The picker `best` takes the best scores of every worker that the \
         filters keep: it does not draw first. A picker that draws first spares the pass only \
         where the workers that its host lists join its draw, as `best` with a `sample` does: \
         the scorer `prefix-affinity` weighs every worker that holds a request's prefix (its \
         `Scorer::weighs_every_holder` answers yes). Where each worker holds a load report its \
         scorers are asked by rank: a later scorer scores only the workers that the ranks ahead \
         of it leave in front."
    );
    assert_eq!(read, whole);
    let sampled = format!(r#"{{"score":[{decays}],"pick":{{"best":{{"sample":4}}}}}}"#);
    let (row, _) = said(&sampled);
    assert_eq!(
        row,
        "the workers that the picker `best` draws and the workers that its host lists for the \
         request, in a list of 16 workers or more that the picker draws over. The host lists \
         the workers that hold the request's prefix: a request handed no such list, or one \
         longer than the picker's sample, reads every worker."
    );

    let (row, read) = said(r#"{"score":["consistent-hash"],"pick":"power-of-two"}"#);
    assert_eq!(
        row,
        "every worker. The scorer `consistent-hash` places a request with a routing key by \
         itself as its profile's one scorer, but the picker `power-of-two` does not say that \
         it takes the best scores of every worker (its `Picker::takes_best` answers no, the \
         default). Once each filter and the picker say so, as the picker `best` does, such a \
         request takes no pass over every worker."
    );
    assert_eq!(read, whole);

    let (row, read) = said(r#"{"score":["consistent-hash","least-requests"],"pick":"best"}"#);
    assert_eq!(
        row,
        "every worker. The scorer `consistent-hash` places a request with a routing key by \
         itself only as its profile's one scorer: the scorer `least-requests` beside it ends \
         that, whatever its method answers."
    );
    assert_eq!(read, whole);

    // The host lists no workers for a profile that never asks for holders.
    let (row, read) = said(r#"{"score":["least-load"],"pick":{"best":{"sample":4}}}"#);
    assert_eq!(
        row,
        "every worker. The picker `best` draws only beside the workers that its host lists for \
         a request, and its host lists none for this profile. Where a stage of the profile \
         reads such a list, as `prefix-affinity` does, a request reads only the workers drawn \
         and listed."
    );
    assert_eq!(read, whole);
    let (row, _) = said(r#"{"score":["prefix-affinity"],"pick":{"best":{"sample":4}}}"#);
    assert_eq!(
        row,
        "the workers that the picker `best` draws and the workers that its host lists for the \
         request, in a list of 16 workers or more that the picker draws over. The host lists \
         the workers that hold the request's prefix: a request handed no such list reads every \
         worker."
    );

    // Ranking can narrow later scorers' input without avoiding the first pass.
    let (row, read) = said(r#"{"score":["prefix-affinity"],"pick":"best"}"#);
    assert!(
        row.starts_with("every worker. The picker `best` takes the best"),
        "{row}"
    );
    assert!(
        row.ends_with(
            "Where each worker holds a load report its scorers are asked by rank: a later \
             scorer scores only the workers that the ranks ahead of it leave in front."
        ),
        "{row}"
    );
    assert_eq!(read, whole);
}

/// A scorer sees holders outside the sample only if the host's list joins the draw.
#[test]
fn a_draws_row_says_what_a_scorer_that_reads_holders_is_handed() {
    let drawn = "the workers that the picker `power-of-two` draws, in a list of 8 workers or \
                 more: each filter and scorer of the profile reads a worker by that worker \
                 alone. Below 16 workers the list must be ready and without ranks, and the \
                 request must have no session key.";
    let plain = engine_under(r#"{"score":["least-requests"],"pick":"power-of-two"}"#);
    assert_eq!(reads(&plain, "mine", "single"), drawn);
    assert_eq!(drew(&plain, "any"), (true, None));

    let holders = r#"{"score":["prefix-affinity","least-requests"],"pick":"power-of-two"}"#;
    let engine = engine_under(holders);
    assert_eq!(
        reads(&engine, "mine", "single"),
        format!(
            "{drawn} The scorer `prefix-affinity` then scores only the workers drawn: a request \
             returns to a worker that holds its prefix only where the draw lands on one. Under \
             `best` with a `sample` the holders join the draw."
        )
    );
    assert_eq!(drew(&engine, "any"), (true, None));

    let pair = engine_of(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"side":{holders}}},"bindings":[
            {{"match":{{"model":"*"}},"plan":"pd-pair",
              "profile":{{"prefill":"side","decode":"side"}}}}]}}"#
    ));
    for side in ["prefill", "decode"] {
        let said = reads(&pair, "side", side);
        assert!(
            !said.contains("then scores only the workers drawn"),
            "{said}"
        );
    }
}

/// Labels rule out a draw but still allow a pick among the labelled workers.
#[test]
fn a_bindings_labels_take_a_drawing_profile_to_a_pass() {
    let engine = engine_of(
        r#"{"apiVersion":"smg.policy/v1","view":{"labels":["zone"]},"profiles":{
            "two":{"score":["least-requests"],"pick":"power-of-two"},
            "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
            "bindings":[
            {"match":{"model":"zoned-*"},"labels":["zone"],"profile":"two"},
            {"match":{"model":"turned-*"},"labels":["zone"],"profile":"turns"},
            {"match":{"model":"*"},"profile":"two"}]}"#,
    );
    let held = "every worker that carries its binding's labels (`labels`): a request \
                held to those workers takes a pass over them, whatever its stages say. Under a \
                binding that lists no label, this profile's stages spare the pass.";
    let free = "- two, single: the workers that the picker `power-of-two` draws, in a list of \
                16 workers or more: each filter and scorer of the profile reads a worker by \
                that worker alone.";
    let picked = "- turns, single: one pick of the picker `round-robin` among the workers that \
                  carry its binding's labels, with no pass over every worker.";
    let two = format!("- two, single: {held}");
    assert_eq!(rows(&engine), [picked.to_owned(), two, free.to_owned()]);
}

/// A canary can cost a controller a step even though only the live profile gets a row.
#[test]
fn a_profile_that_no_binding_names_as_its_own_has_no_row() {
    let engine = engine_of(
        r#"{"apiVersion":"smg.policy/v1","profiles":{
            "own":{"score":["least-requests"],"pick":"power-of-two"},
            "second":{"score":["team-scorer"],"pick":"best"},
            "beside":{"score":["team-scorer"],"pick":"best"},
            "spare":{"score":["team-scorer"],"pick":"best"}},
            "bindings":[
            {"match":{"model":"canaried-*"},"profile":"own",
              "canary":{"profile":"second","percent":5}},
            {"match":{"model":"*"},"profile":"own","shadow":"beside"}]}"#,
    );
    let said = rows(&engine);
    assert_eq!(said.len(), 2, "{said:#?}");
    assert!(said[0].starts_with("- own, single: the workers that the picker `power-of-two` draws"));
    assert!(said[1].starts_with("- own, single: every worker.") && said[1].contains("shadow"));
    assert!(engine.refuses_by_reports("canaried-1", Phase::Single));
    assert!(!engine.refuses_by_reports("shadowed", Phase::Single));
}

/// A scope or a host's own draw needs every record even when the scorer reads each worker alone.
#[test]
fn a_scope_and_a_hosts_own_draw_are_handed_every_worker() {
    let plain = engine_under(r#"{"score":["least-requests"],"pick":"power-of-two"}"#);
    assert!(told_its_draw(&plain, "any"));

    let scope = "every worker. The scorer `scoped-scorer` holds a decision scope (its \
                 `Scorer::scope` answers one), and a scope is opened over every worker of the \
                 list. A request reads fewer workers only once no stage of the profile holds a \
                 scope.";
    let scoped = engine_under(r#"{"score":["scoped-scorer"],"pick":"power-of-two"}"#);
    assert_eq!(reads(&scoped, "mine", "single"), scope);
    assert!(!told_its_draw(&scoped, "any"));
    // A picker change leaves the scope in place.
    let best = engine_under(r#"{"score":["scoped-scorer"],"pick":"best"}"#);
    assert_eq!(reads(&best, "mine", "single"), scope);

    let own_draw = "every worker. The picker `own-draw` draws first (its `Picker::draws_first` \
                    answers yes), but it is none of the crate's own pickers: in a host's own \
                    process it is handed every worker of the list. A request reads fewer \
                    workers only under one of the crate's own pickers that draw first, as \
                    `power-of-two` does.";
    let own = engine_under(r#"{"score":["least-requests"],"pick":"own-draw"}"#);
    assert_eq!(reads(&own, "mine", "single"), own_draw);
    assert!(!told_its_draw(&own, "any"));
    let kept = engine_under(r#"{"score":["team-scorer"],"pick":"own-draw"}"#);
    assert_eq!(
        reads(&kept, "mine", "single"),
        "every worker. The picker `own-draw` draws first (its `Picker::draws_first` answers \
         yes), but it is none of the crate's own pickers: in a host's own process it is \
         handed every worker of the list. Changing the picker alone cannot enable a draw of \
         two because the scorer `team-scorer` does not say that it scores a worker from that \
         worker alone (its `Scorer::row_wise` answers no, the default)."
    );
    assert!(!told_its_draw(&kept, "any"));
    // For a sole ring the picker must take the best scores.
    let ring = engine_under(r#"{"score":["consistent-hash"],"pick":"own-draw"}"#);
    assert_eq!(
        reads(&ring, "mine", "single"),
        "every worker. The scorer `consistent-hash` places a request with a routing key by \
         itself as its profile's one scorer, but the picker `own-draw` does not say that it \
         takes the best scores of every worker (its `Picker::takes_best` answers no, the \
         default). Once each filter and the picker say so, as the picker `best` does, such a \
         request takes no pass over every worker."
    );
    assert!(!told_its_draw(&ring, "any"));

    let pair = engine_of(
        r#"{"apiVersion":"smg.policy/v1","profiles":{
            "side":{"score":["scoped-scorer"],"pick":"power-of-two"}},"bindings":[
            {"match":{"model":"*"},"plan":"pd-pair",
              "profile":{"prefill":"side","decode":"side"}}]}"#,
    );
    for side in ["prefill", "decode"] {
        let said = reads(&pair, "side", side);
        let scope = "every worker of its side. The scorer `scoped-scorer` holds a decision scope";
        assert!(said.starts_with(scope), "{said}");
    }
}

#[test]
fn only_a_single_place_is_told_of_its_hash_ring() {
    let hash = r#""consistent-hash""#;
    let best = "as the picker `best` does";
    let both = r#""consistent-hash","least-requests""#;
    let pair = r#""plan":"pd-pair","profile":{"prefill":"ring","decode":"ring"}"#;
    let epd = r#""plan":"epd","profile":{"encode":"ring","prefill":"ring","decode":"ring"}"#;
    for (picker, scorers, advice) in [
        ("own-draw", hash, best),
        ("power-of-two", hash, best),
        ("best", hash, "the worker that the hash ring names"),
        ("best", both, "beside it ends that"),
    ] {
        let profile = format!(r#"{{"score":[{scorers}],"pick":"{picker}"}}"#);
        let engine = engine_under(&profile);
        let row = reads(&engine, "mine", "single");
        assert!(row.contains(advice), "{picker}: {row}");

        if scorers == hash {
            let mut document = PolicySpec::preset("manual").expect("the sessions rule");
            let ring = serde_json::from_str(&profile).expect("a profile");
            document.profiles.insert("manual".into(), ring);
            let engine = engine_of(&serde_json::to_string(&document).expect("a spec"));
            let row = reads(&engine, "manual", "single");
            assert!(
                row.contains(advice) && row.contains("no session key"),
                "{row}"
            );
            assert!(
                row.contains("a new session key reads every worker"),
                "{row}"
            );
        }

        for binding in [pair, epd] {
            let engine = engine_of(&format!(
                r#"{{"apiVersion":"smg.policy/v1","profiles":{{"ring":{profile}}},
                    "bindings":[{{"match":{{"model":"paired"}},{binding}}},
                                {{"match":{{"model":"single"}},"profile":"ring"}}]}}"#
            ));
            assert!(!engine.pairs_drawn());
            assert_eq!(reads(&engine, "ring", "single"), row);
            for side in ["prefill", "decode"] {
                let row = reads(&engine, "ring", side);
                assert!(
                    row.starts_with("every worker of its side."),
                    "{binding}: {row}"
                );
                assert!(row.contains("`Scorer::row_wise`"), "{binding}: {row}");
                assert!(!row.contains("routing key"), "{binding}: {row}");
                if picker == "own-draw" {
                    assert!(
                        !row.contains("`best`") && !row.contains("power-of-two"),
                        "{row}"
                    );
                }
            }
        }
        for (binding, reason) in [
            (
                r#""labels":["zone"],"profile":"ring""#,
                "that carries its binding's labels",
            ),
            (r#""shadow":"other","profile":"ring""#, "shadow"),
        ] {
            let engine = engine_of(&format!(
                r#"{{"apiVersion":"smg.policy/v1","view":{{"labels":["zone"]}},
                    "profiles":{{"ring":{profile},"other":{{"pick":"random"}}}},
                    "bindings":[{{"match":{{"model":"*"}},{binding}}}]}}"#
            ));
            let row = reads(&engine, "ring", "single");
            assert!(row.starts_with("every worker"), "{binding}: {row}");
            assert!(row.contains(reason), "{binding}: {row}");
            assert!(!row.contains("routing key"), "{binding}: {row}");
        }
    }
}
