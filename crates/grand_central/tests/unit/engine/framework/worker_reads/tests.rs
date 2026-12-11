//! The cases of what a request reads of its workers, by profile: each row
//! whole, and a decision of the profile that reads what its row says. One
//! pick decides a single request's place, a pair is asked by its sides'
//! draws and a host holds a binding's labels in a build with the engine
//! over worker lists, so the cases are that build's.

#![cfg(feature = "in-process")]

use super::{
    super::{DecisionScope, Picker, Scorer, TieBand},
    *,
};
use crate::{
    document::spec::{PolicySpec, PRESETS},
    engine::{
        decision::Targets,
        view::{Candidate, Constraints, Health, PoolFacts, RequestFacts, WorkerId},
        Scratch,
    },
    stages::{Lifecycle, StageRegistry},
};

/// A scorer of a host's own that answers none of the engine's questions of
/// what a stage costs: each keeps its default, as each does under a
/// plugin's stage.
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

/// A scorer of a host's own that scores a worker from that worker alone,
/// and holds a decision scope to open.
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

/// A picker of a host's own that says it draws first.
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

/// The engine of `document`, a spec in JSON, over the stock stages and a
/// host's own: `team-scorer`, `scoped-scorer` and the picker `own-draw`.
/// The host holds a labelled binding's requests to the workers that carry
/// its labels.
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

/// The engine of a spec of one profile, `mine`, which every model's
/// requests take: `profile` is the profile in JSON.
fn engine_under(profile: &str) -> Engine {
    engine_of(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"mine":{profile}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"mine"}}]}}"#
    ))
}

/// The rows the engine says of what its profiles read, one a line.
fn rows(engine: &Engine) -> Vec<String> {
    let said = engine.worker_reads().to_string();
    said.lines().map(str::to_owned).collect()
}

/// The words of the row of `profile` at `place`, behind its label.
fn reads(engine: &Engine, profile: &str, place: &str) -> String {
    let label = format!("- {profile}, {place}: ");
    let rows = rows(engine);
    let mut found = rows.iter().filter_map(|row| row.strip_prefix(&label));
    let said = found.next().map(str::to_owned);
    said.unwrap_or_else(|| panic!("no row of {profile} at {place} in {rows:#?}"))
}

/// `rows` ready workers, each with some requests in flight.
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

/// Whether the engine over a host's worker lists is told the draw of a
/// plain request of `model` ahead of the records of 64 workers: it then
/// writes the records of the workers drawn, and of no other.
fn told_its_draw(engine: &Engine, model: &str) -> bool {
    let facts = RequestFacts {
        model,
        seed: 7,
        ..RequestFacts::default()
    };
    let drawn = engine.drawn_for(&facts, &PoolFacts::default(), 64);
    drawn.is_some()
}

/// Whether a plain request of `model` is decided by a draw over 64
/// workers, and how many workers its stages were left where it is not.
/// The engine over a host's worker lists is told the draw where the
/// decision draws, and nowhere else.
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

/// A pair is decided by its sides' draws only where both sides draw. So a
/// pair with one side that does not draw reads every worker on both sides:
/// the side that does not names its own cause, and the side that would
/// draw names the other. The engine's own word of its pairs says the same.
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

    // Two sides that each draw for every request, of two kinds: the rule
    // of a pair's draws is said whole.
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

    // An encode request's items are decided by a pass of their own.
    let side = "power_of_two";
    let three = PolicySpec::epd_presets("consistent_hashing", side, side).expect("the presets");
    let three = three.validate().expect("the presets validate");
    assert_eq!(
        reads(&three, "encode", "encode"),
        "every encoder: each item of an encode request is decided by a pass of its own, and \
         none by a draw."
    );
    assert!(reads(&three, "prefill", "prefill").starts_with("the workers that the picker"));
}

/// The `manual` picker leaves the placement to its binding's sessions
/// rule, whose assignment places a request among the workers the filters
/// keep: a pass over every worker. Under the preset's rule, which assigns
/// at random, one pick decides a single request that states no key, where
/// the engine over a host's worker lists asks it. Under a rule that
/// assigns by load, a request with no key takes the pass too.
#[test]
fn a_picker_that_leaves_the_placement_to_its_rule_reads_every_worker_but_for_one_pick() {
    let document = PolicySpec::preset("manual").expect("a built-in preset");
    let mut by_load = serde_json::to_value(&document).expect("the preset in JSON");
    let engine = document.validate().expect("the preset validates");
    assert_eq!(
        reads(&engine, "manual", "single"),
        "one pick for a request that states no session key, with no pass over every worker. \
         Its binding's sessions rule places a request that states one."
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

/// The spec of the three profiles the report's page shows: the built-in
/// pick of two, a profile of stock scorers under `best`, and one with a
/// stage that answers none of the engine's questions, as a plugin's does.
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

/// A row says what a request reads. A row of a pass then names its cause,
/// a stage by its name and the method it answers by, and what would spare
/// the pass. The rows stand in the order of the spec's profiles, and a
/// decision of each profile reads what its row says.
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
    // The marks the rows are read off stand as the stages answer.
    assert!(engine.refuses_by_reports("other", Phase::Single));
    assert!(!engine.refuses_by_reports("two-1", Phase::Single));
}

/// What a single request of each preset reads, by its row's first words.
/// One pick decides a place where the engine over a host's worker lists
/// asks it.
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
            "the workers that the picker `power-of-two` draws, in a list of 16",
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
            "one pick for a request that states no session key",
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
        // The row is the preset's one: no built-in stage costs a served
        // controller its step, and a request of another phase that the
        // preset's `single` binding decides has no row.
        let rows = rows(&engine);
        assert_eq!(rows.len(), 1, "{name}: {rows:#?}");
    }
    // A hash ring places a request with a routing key by itself, and one
    // pick places a request with none.
    let document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let ring = document.validate().expect("the preset validates");
    assert_eq!(
        reads(&ring, "consistent_hashing", "single"),
        "the worker that the hash ring names, for a request with a routing key: the scorer \
         `consistent-hash` places it by itself, with no pass over every worker. A request with \
         no key takes one pick."
    );
}

/// Each cause of a pass is named by the stage that causes it, and a
/// decision of the profile reads every worker. A profile no stage of which
/// causes one draws.
#[test]
fn a_pass_names_the_stage_that_causes_it() {
    let said = |profile: &str| {
        let engine = engine_under(profile);
        (reads(&engine, "mine", "single"), drew(&engine, "any"))
    };
    let whole = (false, Some(64));

    // A scorer that does not say that it scores a worker from that worker
    // alone keeps a picker that draws first off its draw.
    let (row, read) = said(r#"{"score":["team-scorer"],"pick":"power-of-two"}"#);
    assert_eq!(
        row,
        "every worker. The scorer `team-scorer` does not say that it scores a worker from that \
         worker alone (its `Scorer::row_wise` answers no, the default). Once every filter and \
         scorer of the profile says so, a request reads only the workers that the picker \
         `power-of-two` draws."
    );
    assert_eq!(read, whole);

    // Under `best` the picker is the cause, and such a scorer would keep
    // a picker that draws off its draw too.
    let (row, read) = said(r#"{"score":["team-scorer"],"pick":"best"}"#);
    assert_eq!(
        row,
        "every worker. The picker `best` takes the best scores of every worker that the \
         filters keep: it does not draw first. A picker that draws first would not spare the \
         pass either: the scorer `team-scorer` does not say that it scores a worker from that \
         worker alone (its `Scorer::row_wise` answers no, the default)."
    );
    assert_eq!(read, whole);

    // A scorer that weighs every holder is handed them by a picker whose
    // draw the listed workers join: the row names such a picker, and under
    // it the profile draws beside the workers that its host lists.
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

    // The hash ring's scorer places a keyed request by itself under a
    // picker that takes the best scores, and under no other.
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

    // A second scorer beside the ring's ends that, whatever it answers.
    let (row, read) = said(r#"{"score":["consistent-hash","least-requests"],"pick":"best"}"#);
    assert_eq!(
        row,
        "every worker. The scorer `consistent-hash` places a request with a routing key by \
         itself only as its profile's one scorer: the scorer `least-requests` beside it ends \
         that, whatever its method answers."
    );
    assert_eq!(read, whole);

    // `best` with a sample draws beside the workers its host lists for a
    // request, and a profile no stage of which reads such a list is listed
    // none.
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

    // A profile whose leading scorers are ranks is asked by rank, over
    // every worker all the same.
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

/// A scorer that reads who holds a request's prefix is handed the workers
/// drawn, under a picker that the listed workers do not join. So the row
/// of a profile that draws for every request says what such a scorer then
/// scores, and what would hand it the holders. The row of a profile whose
/// scorers read a worker's own load says its draw alone. A pair of such a
/// profile is decided whole: no side's row holds the sentence.
#[test]
fn a_draws_row_says_what_a_scorer_that_reads_holders_is_handed() {
    let drawn = "the workers that the picker `power-of-two` draws, in a list of 16 workers or \
                 more: each filter and scorer of the profile reads a worker by that worker \
                 alone.";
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

/// A request of a binding that lists labels is held to the workers that
/// carry them, and a request held so is decided by no draw: the row of a
/// profile that draws says so under such a binding, and says its draw
/// under a binding that lists none. A profile that one pick decides is
/// picked among the labelled workers, where the engine over a host's
/// worker lists asks that pick.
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
    // The engine over a host's worker lists asks a single request's place
    // its pick, and a request's of no other phase: such a request has no
    // row.
    let two = format!("- two, single: {held}");
    assert_eq!(rows(&engine), [picked.to_owned(), two, free.to_owned()]);
}

/// A profile that no binding names as its own decides at no place, so it
/// has no row, a served controller's among them: one that a binding names
/// as its canary or its shadow alone, and one that no binding names. Each
/// of the three here holds a stage that keeps every default. The step that
/// the canary's stage costs a served controller is real, and no row says
/// it.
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
    assert_eq!(
        rows(&engine),
        [
            "- own, single: the workers that the picker `power-of-two` draws, in a list of 16 \
             workers or more: each filter and scorer of the profile reads a worker by that \
             worker alone."
        ]
    );
    assert_eq!(drew(&engine, "shadowed"), (true, None));
    assert!(engine.refuses_by_reports("canaried-1", Phase::Single));
    assert!(!engine.refuses_by_reports("shadowed", Phase::Single));
}

/// The engine over a host's worker lists writes the records of the workers
/// drawn alone only where it is told the draw ahead of them: under no
/// decision scope, and under one of the crate's own pickers. A stage that
/// holds a scope and scores a worker from that worker alone, and a host's
/// own picker that draws first, each read every worker there. The row
/// names the stage, and that engine is told no draw of such a profile.
/// Each of the two rows says what must change and promises nothing of the
/// profile's other stages, so it stands ahead of another stage's row.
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
    // Under a picker that draws nothing first, the picker's row would
    // promise a draw that the scope does not allow.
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
    // Beside a scorer that keeps the pass, that scorer's row would promise
    // this picker's draw.
    let kept = engine_under(r#"{"score":["team-scorer"],"pick":"own-draw"}"#);
    assert_eq!(reads(&kept, "mine", "single"), own_draw);
    assert!(!told_its_draw(&kept, "any"));
    // A sole hash ring is spared by a picker that takes the best scores,
    // so its row names `best`, not a picker that draws.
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

    // A pair's side under such a stage is decided by no draw either.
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
