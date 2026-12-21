use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use super::{Found, StageKind, StageRegistry, StageRegistryError};
use crate::{
    document::{
        spec::{self, PickSpec, ScoreSpec, FILTERS, PICKERS, SCORERS},
        PolicySpec, SpecError,
    },
    engine::{
        decision::KEPT, Candidate, Constraints, Engine, Filter, Health, Picker, PoolFacts,
        RequestFacts, Scorer, Scratch, Targets, TieBand, WorkerId, BINDING, TARGET_WORKER,
    },
    stages::{pickers::target_of, Lifecycle},
};

mod filter_parameters;
mod kept_names;
mod picker_parameters;
mod scorer_parameters;

#[derive(Debug)]
struct OddIds;

impl Filter for OddIds {
    fn name(&self) -> &'static str {
        "odd-ids"
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        candidate.id.0 % 2 == 1
    }
}

fn id_shares(candidates: &[Candidate], kept: &[u32], out: &mut [f32]) {
    let top = kept
        .iter()
        .map(|&i| candidates[i as usize].id.0)
        .max()
        .unwrap_or(1);
    for (slot, &i) in out.iter_mut().zip(kept) {
        *slot = candidates[i as usize].id.0 as f32 / top as f32;
    }
}

#[derive(Debug)]
struct HighId;

impl Lifecycle for HighId {}

impl Scorer for HighId {
    fn name(&self) -> &'static str {
        "high-id"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        id_shares(candidates, kept, out);
        TieBand::NORMALIZED
    }
}

#[derive(Debug)]
struct LowId;

impl Lifecycle for LowId {}

impl Scorer for LowId {
    fn name(&self) -> &'static str {
        "low-id"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        id_shares(candidates, kept, out);
        for slot in out.iter_mut() {
            *slot = 1.0 - *slot;
        }
        TieBand::NORMALIZED
    }
}

#[derive(Debug)]
struct Worst;

impl Lifecycle for Worst {}

impl Picker for Worst {
    fn name(&self) -> &'static str {
        "worst"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let worst = kept
            .iter()
            .zip(scores)
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&i, _)| i);
        if let Some(i) = worst {
            out.push(target_of(&candidates[i as usize]));
        }
    }
}

fn catalog() -> StageRegistry {
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("odd-ids", || Box::new(OddIds))
        .and_then(|catalog| catalog.scorer("high-id", || Box::new(HighId)))
        .and_then(|catalog| catalog.scorer("low-id", || Box::new(LowId)))
        .and_then(|catalog| catalog.picker("worst", || Box::new(Worst)))
        .expect("four free names");
    catalog
}

#[derive(Debug)]
struct Kept;

impl Lifecycle for Kept {
    fn needs_lifecycle(&self) -> bool {
        true
    }
}

impl Scorer for Kept {
    fn name(&self) -> &'static str {
        "kept"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        id_shares(candidates, kept, out);
        TieBand::NORMALIZED
    }
}

#[derive(Debug)]
struct KeptPick;

impl Lifecycle for KeptPick {
    fn needs_lifecycle(&self) -> bool {
        true
    }
}

impl Picker for KeptPick {
    fn name(&self) -> &'static str {
        "kept-pick"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Worst.pick(facts, candidates, kept, scores, band, out);
    }
}

fn kept_catalog() -> StageRegistry {
    let mut catalog = catalog();
    catalog
        .scorer("kept", || Box::new(Kept))
        .and_then(|catalog| catalog.picker("kept-pick", || Box::new(KeptPick)))
        .expect("two free names");
    catalog
}

fn spec(profile: &str) -> PolicySpec {
    serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{profile}}}}}"#
    ))
    .expect("a well-formed document")
}

fn pick(engine: &Engine) -> Option<WorkerId> {
    let fleet: Vec<Candidate> = (0..4)
        .map(|position| Candidate {
            position,
            id: WorkerId(u64::from(position) + 1),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect();
    let facts = RequestFacts {
        model: "a-model",
        ..RequestFacts::default()
    };
    let pool = PoolFacts {
        pool_size: 4,
        ..PoolFacts::default()
    };
    let decision = engine.decide(
        &facts,
        &pool,
        &fleet,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .map(|target| target.id)
}

fn pick_of(profile: &str) -> Option<WorkerId> {
    let engine = spec(profile)
        .validate_in(&catalog(), &[])
        .expect("the document names stages the catalog holds");
    pick(&engine)
}

#[test]
fn a_stage_that_needs_the_lifecycle_is_built_where_the_hosts_leases_are_on_file() {
    let on_file = kept_catalog();
    for profile in [
        r#"{"score":["kept"],"pick":"best"}"#,
        r#"{"score":["high-id",{"kept":{"weight":2}}],"pick":"best"}"#,
        r#"{"score":["high-id"],"pick":"kept-pick"}"#,
    ] {
        let engine = spec(profile)
            .validate_in(&on_file, &[])
            .expect("that host makes the calls too");
        assert!(engine.needs_lifecycle(), "{profile}");
    }
    let shape = spec(r#"{"score":["kept"],"pick":"manual"}"#)
        .validate_in(&on_file, &[])
        .err();
    assert!(
        matches!(&shape, Some(SpecError::PickerRunsNoScorer { .. })),
        "{shape:?}"
    );
    let engine =
        spec(r#"{"filter":["odd-ids"],"score":["high-id","least-requests"],"pick":"worst"}"#)
            .validate_in(&on_file, &[])
            .expect("no stage of the document needs the calls");
    assert!(!engine.needs_lifecycle());
}

#[test]
fn a_host_that_makes_the_calls_runs_a_stage_that_needs_them() {
    let served = kept_catalog();
    for profile in [
        r#"{"score":["kept"],"pick":"best"}"#,
        r#"{"score":["high-id"],"pick":"kept-pick"}"#,
    ] {
        let engine = spec(profile)
            .validate_in(&served, &[])
            .expect("the host makes the calls");
        assert!(engine.needs_lifecycle(), "{profile}");
    }
    let plain = spec(r#"{"score":["high-id"],"pick":"worst"}"#)
        .validate_in(&served, &[])
        .expect("stages the catalog holds");
    assert!(!plain.needs_lifecycle());
}

#[test]
fn a_document_names_a_stage_in_code_as_it_names_a_built_in() {
    assert_eq!(
        pick_of(r#"{"filter":["healthy"],"score":["high-id"],"pick":"best"}"#),
        Some(WorkerId(4))
    );
    assert_eq!(
        pick_of(r#"{"filter":["healthy","odd-ids"],"score":["high-id"],"pick":"best"}"#),
        Some(WorkerId(3))
    );
    assert_eq!(
        pick_of(r#"{"filter":["odd-ids"],"score":["high-id"],"pick":"worst"}"#),
        Some(WorkerId(1))
    );
    assert_eq!(
        pick_of(r#"{"score":["least-requests","low-id"],"pick":"best"}"#),
        Some(WorkerId(1))
    );
}

#[test]
fn the_weight_a_document_gives_a_scorer_in_code_reaches_the_profile() {
    assert_eq!(
        pick_of(r#"{"score":[{"high-id":{"weight":3}},{"low-id":{"weight":1}}],"pick":"best"}"#),
        Some(WorkerId(4))
    );
    assert_eq!(
        pick_of(r#"{"score":[{"high-id":{"weight":1}},{"low-id":{"weight":3}}],"pick":"best"}"#),
        Some(WorkerId(1))
    );
    for one in [r#""high-id""#, r#"{"high-id":{}}"#] {
        let against = |weight: &str| {
            pick_of(&format!(
                r#"{{"score":[{one},{{"low-id":{{"weight":{weight}}}}}],"pick":"best"}}"#
            ))
        };
        assert_eq!(against("1.5"), Some(WorkerId(1)), "{one}");
        assert_eq!(against("0.5"), Some(WorkerId(4)), "{one}");
    }
}

#[test]
fn a_yaml_document_names_a_scorer_in_code_with_its_weight() {
    let document = "apiVersion: smg.policy/v1
profiles:
  p:
    filter: [healthy, odd-ids]
    score:
      - high-id: { weight: 1 }
      - low-id: { weight: 3 }
      - least-requests
    pick: best
";
    let read: PolicySpec = serde_yaml::from_str(document).expect("a well-formed document");
    let engine = read.validate_in(&catalog(), &[]).expect("validates");
    assert_eq!(pick(&engine), Some(WorkerId(1)));
}

#[test]
fn a_held_name_is_refused_at_registration_in_every_kind() {
    let mut catalog = catalog();
    let held = |name, held| Err(StageRegistryError::Held { name, held });
    assert_eq!(
        catalog
            .scorer("least-load", || Box::new(HighId))
            .map(|_| ()),
        held("least-load", StageKind::Scorer)
    );
    assert_eq!(
        catalog.filter("best", || Box::new(OddIds)).map(|_| ()),
        held("best", StageKind::Picker)
    );
    assert_eq!(
        catalog.picker("healthy", || Box::new(Worst)).map(|_| ()),
        held("healthy", StageKind::Filter)
    );
    assert_eq!(
        catalog
            .scorer("best-with-temperature", || Box::new(HighId))
            .map(|_| ()),
        held("best-with-temperature", StageKind::Picker)
    );
    assert_eq!(
        catalog.scorer("high-id", || Box::new(HighId)).map(|_| ()),
        held("high-id", StageKind::Scorer)
    );
    assert_eq!(
        catalog.picker("odd-ids", || Box::new(Worst)).map(|_| ()),
        held("odd-ids", StageKind::Filter)
    );
    assert_eq!(catalog.scorers().count(), SCORERS.len() + 2);
}

#[test]
fn a_stage_registered_under_another_name_than_its_own_is_refused() {
    let mut catalog = StageRegistry::builtin();
    assert_eq!(
        catalog.scorer("by-id", || Box::new(HighId)).map(|_| ()),
        Err(StageRegistryError::Misnamed {
            kind: StageKind::Scorer,
            name: "by-id",
            answers: "high-id",
        })
    );
    assert_eq!(
        catalog.filter("odd", || Box::new(OddIds)).map(|_| ()),
        Err(StageRegistryError::Misnamed {
            kind: StageKind::Filter,
            name: "odd",
            answers: "odd-ids",
        })
    );
    assert_eq!(
        catalog.picker("last", || Box::new(Worst)).map(|_| ()),
        Err(StageRegistryError::Misnamed {
            kind: StageKind::Picker,
            name: "last",
            answers: "worst",
        })
    );
    assert!(catalog.scorers().eq(SCORERS.iter().copied()));
}

#[test]
fn a_name_no_catalog_holds_is_refused_by_profile_and_name_in_both_forms() {
    let unknown = |profile: &str, catalog: &StageRegistry| {
        spec(profile)
            .validate_in(catalog, &[])
            .expect_err("refused")
    };
    let scorer = |name: &str| SpecError::UnknownScorer {
        profile: "p".into(),
        name: name.into(),
    };
    let catalog = catalog();
    assert_eq!(
        unknown(r#"{"score":["by-id"],"pick":"best"}"#, &catalog),
        scorer("by-id")
    );
    assert_eq!(
        unknown(
            r#"{"score":[{"by-id":{"weight":2}}],"pick":"best"}"#,
            &catalog
        ),
        scorer("by-id")
    );
    assert_eq!(
        unknown(
            r#"{"score":[{"kv-presure":{"spread":0.3,"ceiling":0.9}}],"pick":"best"}"#,
            &catalog
        ),
        scorer("kv-presure")
    );
    assert_eq!(
        unknown(r#"{"score":[{"kv-presure":7}],"pick":"best"}"#, &catalog),
        scorer("kv-presure")
    );
    assert_eq!(
        unknown(r#"{"filter":["even-ids"],"pick":"best"}"#, &catalog),
        SpecError::UnknownFilter {
            profile: "p".into(),
            name: "even-ids".into(),
        }
    );
    assert_eq!(
        unknown(r#"{"pick":"first"}"#, &catalog),
        SpecError::UnknownPicker {
            profile: "p".into(),
            name: "first".into(),
        }
    );
    let named = spec(r#"{"filter":["odd-ids"],"score":["high-id"],"pick":"worst"}"#);
    assert_eq!(
        named.validate().expect_err("refused"),
        SpecError::UnknownFilter {
            profile: "p".into(),
            name: "odd-ids".into(),
        }
    );
    assert!(named.validate_in(&catalog, &[]).is_ok());
    assert_eq!(
        unknown(r#"{"filter":["high-id"],"pick":"best"}"#, &catalog),
        SpecError::UnknownFilter {
            profile: "p".into(),
            name: "high-id".into(),
        }
    );
}

#[test]
fn a_scorer_in_code_takes_its_weight_alone() {
    let bad = |score: &str| {
        let profile = format!(r#"{{"score":[{score}],"pick":"best"}}"#);
        match spec(&profile).validate_in(&catalog(), &[]) {
            Err(SpecError::BadField { path, .. }) => path,
            other => panic!("{score} validated as {other:?}"),
        }
    };
    assert_eq!(
        bad(r#"{"high-id":{"spread":0.3}}"#),
        "profiles.p.score[0].high-id.spread"
    );
    assert_eq!(
        bad(r#"{"high-id":{"weight":2,"spread":0.3}}"#),
        "profiles.p.score[0].high-id.spread"
    );
    for weight in ["0", "-1", "1e60", r#""2""#, "null", "[2]"] {
        assert_eq!(
            bad(&format!(r#"{{"high-id":{{"weight":{weight}}}}}"#)),
            "profiles.p.score[0].high-id.weight",
            "{weight}"
        );
    }
    for written in ["2", "-1", "0.5", "true", "null", r#""heavy""#, "[]"] {
        assert_eq!(
            bad(&format!(r#"{{"high-id":{written}}}"#)),
            "profiles.p.score[0].high-id",
            "{written}"
        );
    }
    let mut built_in_code = spec(r#"{"score":[],"pick":"best"}"#);
    for profile in built_in_code.profiles.values_mut() {
        profile.score.push(ScoreSpec::Added {
            name: "least-load".into(),
            written: serde_json::json!({ "weight": 2 }),
        });
    }
    assert_eq!(
        built_in_code.validate_in(&catalog(), &[]).map(|_| ()),
        Err(SpecError::BadField {
            path: "profiles.p.score[0]".into(),
            value: "least-load".into(),
            reason: "a scorer added in code: a built-in's parameters are typed",
        })
    );
    let two = serde_json::from_str::<PolicySpec>(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":[{"high-id":{},"low-id":{}}],"pick":"best"}}}"#,
    )
    .expect_err("two keys");
    assert!(two.to_string().contains("single key"), "{two}");
    for name in ["high-id", "least-requests"] {
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"score":[{{"{name}":{{"weight":0,"weight":2}}}}],"pick":"best"}}}}}}"#
        );
        let twice = serde_json::from_str::<PolicySpec>(&json).expect_err("a key twice");
        assert!(
            twice.to_string().contains("duplicate field `weight`"),
            "{twice}"
        );
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    score:\n      - {name}: {{weight: 0, weight: 2}}\n    pick: best\n"
        );
        let twice = serde_yaml::from_str::<PolicySpec>(&yaml).expect_err("a key twice");
        assert!(
            twice.to_string().contains("duplicate field `weight`"),
            "{twice}"
        );
    }
}

#[test]
fn each_generation_gets_a_stage_of_its_own() {
    let built = Arc::new(AtomicUsize::new(0));
    let mut catalog = StageRegistry::builtin();
    let count = Arc::clone(&built);
    catalog
        .scorer("high-id", move || {
            count.fetch_add(1, Ordering::Relaxed);
            Box::new(HighId)
        })
        .expect("a free name");
    assert_eq!(built.load(Ordering::Relaxed), 1);
    let count = Arc::clone(&built);
    let again = catalog.scorer("high-id", move || {
        count.fetch_add(1, Ordering::Relaxed);
        Box::new(HighId)
    });
    assert!(matches!(again, Err(StageRegistryError::Held { .. })));
    assert_eq!(built.load(Ordering::Relaxed), 1);
    let count = Arc::clone(&built);
    let filter = catalog.filter("high-id", move || {
        count.fetch_add(1, Ordering::Relaxed);
        Box::new(OddIds)
    });
    assert!(matches!(filter, Err(StageRegistryError::Held { .. })));
    let count = Arc::clone(&built);
    let picker = catalog.picker("high-id", move || {
        count.fetch_add(1, Ordering::Relaxed);
        Box::new(Worst)
    });
    assert!(matches!(picker, Err(StageRegistryError::Held { .. })));
    assert_eq!(built.load(Ordering::Relaxed), 1);
    let named = spec(r#"{"score":["high-id"],"pick":"best"}"#);
    for generation in 1..=3 {
        let engine = named.validate_in(&catalog, &[]).expect("validates");
        assert_eq!(built.load(Ordering::Relaxed), 1 + generation);
        assert_eq!(pick(&engine), Some(WorkerId(4)));
    }
    spec(r#"{"score":["least-requests"],"pick":"best"}"#)
        .validate_in(&catalog, &[])
        .expect("validates");
    assert_eq!(built.load(Ordering::Relaxed), 4);
}

#[test]
fn an_entry_of_a_scorer_in_code_is_written_as_it_was_read() {
    let score = r#"["high-id",{"low-id":{"weight":0.5}}]"#;
    let read = spec(&format!(r#"{{"score":{score},"pick":"worst"}}"#));
    let again = serde_json::to_value(&read).expect("serializes");
    assert_eq!(again["profiles"]["p"]["score"].to_string(), score);
    assert_eq!(
        serde_json::from_value::<PolicySpec>(again).expect("parses again"),
        read
    );
}

#[test]
fn each_stock_stage_answers_the_name_it_is_held_under() {
    let stock = StageRegistry::builtin();
    for name in FILTERS {
        match stock.find_filter(name).expect("a stock filter") {
            // Every stock filter is built by its factory.
            Found::Built(filter) => assert_eq!(filter.name(), name),
            Found::Misnamed(answers) => panic!("{name}: its factory answers {answers}"),
            _ => panic!("{name}: a stock filter takes no parameter"),
        }
    }
    for name in PICKERS {
        match stock.find_picker(name).expect("a stock picker") {
            Found::Built(picker) => assert_eq!(picker.name(), name),
            Found::Typed => assert_eq!(name, "best-with-temperature"),
            Found::With(_) => panic!("{name}: no stock picker reads a map of its own"),
            Found::Kept => panic!("{name}: no stock picker bears a name the engine keeps"),
            Found::Misnamed(answers) => panic!("{name}: its factory answers {answers}"),
        }
    }
    for &name in SCORERS {
        assert!(
            matches!(stock.find_scorer(name), Some(Found::Typed)),
            "{name}"
        );
    }
}

#[test]
fn the_stock_catalog_is_the_lists_the_spec_publishes() {
    let stock = StageRegistry::builtin();
    assert!(stock.filters().eq(FILTERS), "{stock:?}");
    assert!(stock.scorers().eq(SCORERS.iter().copied()), "{stock:?}");
    assert!(stock.pickers().eq(PICKERS), "{stock:?}");
    for filter in FILTERS {
        assert!(stock.find_filter(filter).is_some(), "{filter}");
    }
    for name in SCORERS.iter().chain(&PICKERS) {
        let profile = if SCORERS.contains(name) {
            format!(r#"{{"score":["{name}"],"pick":"best"}}"#)
        } else {
            format!(r#"{{"score":["least-requests"],"pick":"{name}"}}"#)
        };
        if let Err(unknown @ (SpecError::UnknownScorer { .. } | SpecError::UnknownPicker { .. })) =
            spec(&profile).validate()
        {
            panic!("{name}: {unknown:?}");
        }
    }
}

/// A word added to the sum turns a feature on in every host that says the sum, an SMG gateway among
/// them, so the change that adds one carries a case through the gateway too.
#[cfg(feature = "in-process")]
#[test]
fn the_word_of_the_placing_calls_says_its_sum_and_no_other_word() {
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let words = StageRegistry::builtin()
        .keying_by_binding()
        .following_first_decisions()
        .reading_holders_by_profile()
        .stating_deciding_places()
        .estimating_uncached_tokens();
    assert_eq!(format!("{sum:?}"), format!("{words:?}"));
    assert_ne!(
        format!("{sum:?}"),
        format!("{:?}", StageRegistry::builtin())
    );

    let document = |bindings: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-session-id"],"routing_key":{{"sources":[{{"header":"x-session-id"}}]}}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"random"}}}},
                "bindings":[{bindings}]}}"#
        );
        serde_json::from_str(&text).expect("a well-formed document")
    };
    let mut ruled = document(concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"p","#,
        r#""sessions":"sticky"},{"profile":"p"}"#
    ));
    let rule = serde_json::from_str(r#"{"issue_session_id":true}"#).expect("a sessions rule");
    ruled.set_rule(0, Some(rule));
    let issuing = StageRegistry::builtin().issuing_session_ids();
    let issuing_sum = StageRegistry::builtin()
        .asking_by_placing_calls()
        .issuing_session_ids();
    let issuing_words = StageRegistry::builtin()
        .keying_by_binding()
        .issuing_session_ids();
    assert!(ruled.validate_in(&issuing_sum, &[]).is_ok());
    assert!(ruled.validate_in(&issuing_words, &[]).is_ok());
    assert_eq!(
        ruled.validate_in(&issuing, &[]).err(),
        Some(SpecError::NotAlikeInBuild {
            path: "bindings[1].sessions".to_owned(),
            what: "a sessions key chosen by a fact of the request",
            other: 0,
        })
    );
    let pair: PolicySpec = serde_json::from_str(concat!(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"#,
        r#""p":{"filter":["healthy"],"pick":"random"},"#,
        r#""q":{"filter":["healthy"],"pick":"random"}},"#,
        r#""bindings":[{"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"#,
        r#""canary":{"profile":{"decode":"q"},"percent":5}}]}"#
    ))
    .expect("a well-formed document");
    assert!(pair.validate_in(&sum, &[]).is_ok());
    assert!(pair.validate_in(&words, &[]).is_ok());
    assert_eq!(
        pair.validate().err(),
        Some(SpecError::NotInBuild {
            path: "bindings[0].canary".to_owned(),
            what: "a canary under the pd-pair plan",
        })
    );
    let aware = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let aware = aware.profiles.into_values().next().expect("its profile");
    let mut apart = aware.clone();
    apart.filter.truncate(1);
    let mut rows = document(concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"held"},"#,
        r#"{"profile":"apart"}"#
    ));
    rows.profiles
        .extend([("held".to_owned(), aware), ("apart".to_owned(), apart)]);
    let others = StageRegistry::builtin()
        .keying_by_binding()
        .following_first_decisions()
        .stating_deciding_places()
        .estimating_uncached_tokens();
    let second = || {
        SpecError::NotInBuild {
        path: "bindings[1].profile".to_owned(),
        what: "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request (both must read the same rows: where a `sample` parts them, write `pick: best` on both profiles, or one `sample` on both)",
    }
    };
    assert!(rows.validate_in(&sum, &[]).is_ok());
    assert!(rows.validate_in(&words, &[]).is_ok());
    assert_eq!(rows.validate_in(&others, &[]).err(), Some(second()));
    assert_eq!(rows.validate().err(), Some(second()));
    let ringed: PolicySpec = serde_json::from_str(concat!(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"#,
        r#""p":{"filter":["healthy"],"pick":"random"},"#,
        r#""r":{"filter":["healthy"],"pick":"best","#,
        r#""score":[{"consistent-hash":{"prefix_tokens":256}}]}},"#,
        r#""bindings":[{"profile":"p","canary":{"profile":"r","percent":5}}]}"#
    ))
    .expect("a well-formed document");
    let lender = || StageRegistry::builtin().lending_rings();
    let by_calls = lender().asking_by_placing_calls();
    let stated = lender().stating_deciding_places();
    assert!(ringed.validate_in(&by_calls, &[]).is_ok());
    assert!(ringed.validate_in(&stated, &[]).is_ok());
    assert_eq!(
        ringed.validate_in(&lender(), &[]).err(),
        Some(SpecError::NotInBuild {
            path: "bindings[0].canary.profile".to_owned(),
            what: "a canary profile that reads a hash ring by a place of its own",
        })
    );
    assert!(ringed.validate().is_ok());
    let two_rules: PolicySpec = serde_json::from_str(concat!(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"#,
        r#""near":{"filter":["healthy"],"pick":"best","#,
        r#""score":[{"consistent-hash":{"prefix_tokens":256}}]},"#,
        r#""wide":{"filter":["healthy"],"pick":"best","#,
        r#""score":[{"consistent-hash":{"prefix_tokens":512}}]}},"#,
        r#""bindings":[{"match":{"model":"m","prompt_tokens":{"min":1024}},"profile":"wide"},"#,
        r#"{"profile":"near"}]}"#
    ))
    .expect("a well-formed document");
    assert!(two_rules.validate_in(&by_calls, &[]).is_ok());
    assert!(two_rules.validate_in(&stated, &[]).is_ok());
    assert_eq!(
        two_rules.validate_in(&lender(), &[]).err(),
        Some(SpecError::NotInBuild {
            path: "profiles.wide".to_owned(),
            what: "a second profile that reads a hash ring by a rule of its own for one model's requests in a document that matches by a fact of the request",
        })
    );
    assert!(two_rules.validate().is_ok());
    let estimated = document(concat!(
        r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"p"},"#,
        r#"{"profile":"p"}"#
    ));
    let unestimated = StageRegistry::builtin()
        .keying_by_binding()
        .following_first_decisions()
        .reading_holders_by_profile()
        .stating_deciding_places();
    let lacking = || SpecError::NotInBuild {
        path: "bindings[0].match.uncached_tokens".to_owned(),
        what: "the uncached-tokens matcher",
    };
    assert!(estimated.validate_in(&sum, &[]).is_ok());
    assert!(estimated.validate_in(&words, &[]).is_ok());
    assert_eq!(
        estimated.validate_in(&unestimated, &[]).err(),
        Some(lacking())
    );
    assert_eq!(estimated.validate().err(), Some(lacking()));
    let mut tenant = document(r#"{"match":{"tenant":"acme"},"profile":"p"},{"profile":"p"}"#);
    tenant
        .tenants
        .insert("acme".into(), crate::document::TenantSpec::default());
    let refused = || SpecError::NotInBuild {
        path: "bindings[0].match.tenant".to_owned(),
        what: "the tenant matcher",
    };
    assert_eq!(tenant.validate_in(&sum, &[]).err(), Some(refused()));
    assert_eq!(tenant.validate().err(), Some(refused()));
}
