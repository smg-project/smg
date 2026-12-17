//! A host may register an unused name reserved for engine refusals. If a spec names that stage,
//! validation rejects the name before checking its parameters or calling its factory.
//! A reserved name absent from the requested kind is unknown, even if another kind has it.
//! Validation and `refuses_under` match the whole name, including case.

use std::{cell::Cell, sync::atomic::AtomicBool};

use super::*;
use crate::engine::refuses_under;

thread_local! {
    /// The calls of an [`Under`]'s `name` on this thread, of every kind.
    static ASKED: Cell<usize> = const { Cell::new(0) };
}

fn asked(name: &'static str) -> &'static str {
    ASKED.with(|calls| calls.set(calls.get() + 1));
    name
}

#[derive(Debug)]
struct Under(&'static str);

impl Lifecycle for Under {}

impl Filter for Under {
    fn name(&self) -> &'static str {
        asked(self.0)
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }
}

impl Scorer for Under {
    fn name(&self) -> &'static str {
        asked(self.0)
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

impl Picker for Under {
    fn name(&self) -> &'static str {
        asked(self.0)
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        if let Some(&i) = kept.first() {
            out.push(target_of(&candidates[i as usize]));
        }
    }
}

/// Ways 0 through 5 pair each plain factory (even) with its `_with` counterpart (odd).
fn by_way(
    way: usize,
    catalog: &mut StageRegistry,
    name: &'static str,
    built: &Arc<AtomicUsize>,
) -> Result<(), StageRegistryError> {
    let built = Arc::clone(built);
    let count = move || built.fetch_add(1, Ordering::Relaxed);
    match way {
        0 => catalog.filter(name, move || {
            count();
            Box::new(Under(name))
        }),
        1 => catalog.filter_with(name, move |_| {
            count();
            Ok(Box::new(Under(name)))
        }),
        2 => catalog.scorer(name, move || {
            count();
            Box::new(Under(name))
        }),
        3 => catalog.scorer_with(name, move |_| {
            count();
            Ok(Box::new(Under(name)))
        }),
        4 => catalog.picker(name, move || {
            count();
            Box::new(Under(name))
        }),
        _ => catalog.picker_with(name, move |_| {
            count();
            Ok(Box::new(Under(name)))
        }),
    }
    .map(|_| ())
}

/// `way / 2` must match the stage kind in [`by_way`] so the refusal path names the right entry.
fn naming(way: usize, name: &str, written: bool) -> (StageKind, PolicySpec, String) {
    let entry = if written {
        format!(r#"{{"{name}":{{"weight":2}}}}"#)
    } else {
        format!(r#""{name}""#)
    };
    match way / 2 {
        0 => (
            StageKind::Filter,
            spec(&format!(
                r#"{{"filter":[{entry}],"score":["least-requests"],"pick":"best"}}"#
            )),
            format!("profiles.p.filter[0].{name}"),
        ),
        1 => (
            StageKind::Scorer,
            spec(&format!(r#"{{"score":[{entry}],"pick":"best"}}"#)),
            format!("profiles.p.score[0].{name}"),
        ),
        _ => (
            StageKind::Picker,
            spec(&format!(r#"{{"score":["least-requests"],"pick":{entry}}}"#)),
            format!("profiles.p.pick.{name}"),
        ),
    }
}

fn kept_name(path: String, kind: StageKind, name: &str) -> SpecError {
    SpecError::BadStage {
        path,
        reason: format!(
            "{kind} {name:?} bears a name the engine refuses requests under: register the stage under another name"
        ),
    }
}

/// Use the plain ways (0, 2, 4). Each build answers `later` while the switch is set.
fn turning(
    way: usize,
    catalog: &mut StageRegistry,
    name: &'static str,
    later: &'static str,
) -> Arc<AtomicBool> {
    let turned = Arc::new(AtomicBool::new(false));
    let switch = Arc::clone(&turned);
    let answers = move || {
        if switch.load(Ordering::Relaxed) {
            later
        } else {
            name
        }
    };
    let added = match way {
        0 => catalog.filter(name, move || Box::new(Under(answers()))),
        2 => catalog.scorer(name, move || Box::new(Under(answers()))),
        _ => catalog.picker(name, move || Box::new(Under(answers()))),
    };
    added.expect("a free name that the registration's build answers");
    turned
}

fn misnamed(path: String, kind: StageKind, name: &str, answers: &str) -> SpecError {
    SpecError::BadStage {
        path,
        reason: format!("{kind} registered as {name:?} answers the name {answers:?}"),
    }
}

/// For a free name, registration builds a plain stage once to check its name.
#[test]
fn each_way_to_register_takes_a_name_the_engine_keeps() {
    for name in KEPT {
        for way in 0..6 {
            let mut catalog = StageRegistry::builtin();
            let built = Arc::new(AtomicUsize::new(0));
            let taken = by_way(way, &mut catalog, name, &built);
            assert_eq!(taken, Ok(()), "{name} by way {way}");
            let last = [
                catalog.filters().last(),
                catalog.scorers().last(),
                catalog.pickers().last(),
            ];
            assert_eq!(last[way / 2], Some(name), "{name} by way {way}");
            assert_eq!(built.load(Ordering::Relaxed), usize::from(way % 2 == 0));
            assert_ne!(catalog.own, 0, "a table of the host's own");
        }
    }
}

#[test]
fn a_document_that_names_a_stage_under_a_name_the_engine_keeps_is_refused() {
    let free = spec(r#"{"score":["least-requests"],"pick":"best"}"#);
    for name in KEPT {
        for way in 0..6 {
            let mut catalog = StageRegistry::builtin();
            let built = Arc::new(AtomicUsize::new(0));
            by_way(way, &mut catalog, name, &built).expect("the registry takes the name");
            let at_registration = built.load(Ordering::Relaxed);
            for written in [false, true] {
                let (kind, document, path) = naming(way, name, written);
                assert_eq!(
                    document.validate_in(&catalog, &[]).expect_err("refused"),
                    kept_name(path, kind, name),
                    "{name} by way {way}, written {written}"
                );
            }
            assert_eq!(
                built.load(Ordering::Relaxed),
                at_registration,
                "{name} by way {way}: no factory runs at the check"
            );
            assert!(
                free.validate_in(&catalog, &[]).is_ok(),
                "{name} by way {way}: a document that does not name it"
            );
        }
    }
}

#[test]
fn a_name_the_engine_keeps_that_no_stage_of_the_kind_holds_is_unknown() {
    let refused = |way: usize, catalog: &StageRegistry| {
        let (_, document, _) = naming(way, BINDING, false);
        document.validate_in(catalog, &[]).expect_err("refused")
    };
    let unknown = |way: usize| {
        let (profile, name) = ("p".to_string(), BINDING.to_string());
        match way / 2 {
            0 => SpecError::UnknownFilter { profile, name },
            1 => SpecError::UnknownScorer { profile, name },
            _ => SpecError::UnknownPicker { profile, name },
        }
    };
    let stock = StageRegistry::builtin();
    for way in [0, 2, 4] {
        assert_eq!(refused(way, &stock), unknown(way), "the stock table");
    }
    let mut scorers = StageRegistry::builtin();
    let built = Arc::new(AtomicUsize::new(0));
    by_way(2, &mut scorers, BINDING, &built).expect("the registry takes the name");
    for way in [0, 4] {
        assert_eq!(refused(way, &scorers), unknown(way), "a scorer's name");
    }
}

#[test]
fn a_name_that_only_resembles_one_the_engine_keeps_is_named_as_any_other() {
    let mut catalog = StageRegistry::builtin();
    let added = catalog
        .filter("bindings", || Box::new(Under("bindings")))
        .and_then(|catalog| catalog.filter_with("target", |_| Ok(Box::new(Under("target")))))
        .and_then(|catalog| catalog.scorer("place", || Box::new(Under("place"))))
        .and_then(|catalog| catalog.scorer_with("no-budget", |_| Ok(Box::new(Under("no-budget")))))
        .and_then(|catalog| catalog.picker("partner", || Box::new(Under("partner"))))
        .and_then(|catalog| {
            catalog.picker_with("controllers", |_| Ok(Box::new(Under("controllers"))))
        })
        .map(|_| ());
    assert_eq!(added, Ok(()));
    for pick in ["partner", "controllers"] {
        let document = spec(&format!(
            r#"{{"filter":["bindings","target"],"score":["place","no-budget"],"pick":"{pick}"}}"#
        ));
        let validated = document.validate_in(&catalog, &[]).map(|_| ());
        assert_eq!(validated, Ok(()), "{pick}");
    }
}

/// The engine declines under `binding` when the spec binds no plan for the request.
#[test]
fn a_document_that_names_a_hosts_picker_under_binding_is_refused() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker(BINDING, || Box::new(Under(BINDING)))
        .expect("the registry takes the name");
    assert_eq!(catalog.pickers().last(), Some("binding"));
    let refused = spec(r#"{"score":["least-requests"],"pick":"binding"}"#)
        .validate_in(&catalog, &[])
        .expect_err("refused");
    assert_eq!(refused.field_path(), "profiles.p.pick.binding");
    assert_eq!(
        refused.to_string(),
        "profiles.p.pick.binding: picker \"binding\" bears a name the engine refuses requests \
         under: register the stage under another name"
    );
}

/// Callers rely on `BINDING` and `TARGET_WORKER` identifying engine refusals unambiguously.
#[test]
fn the_engines_names_are_distinct_and_no_stock_stage_holds_one() {
    let mut sorted = KEPT;
    sorted.sort_unstable();
    assert!(
        sorted.windows(2).all(|pair| pair[0] != pair[1]),
        "{sorted:?}"
    );
    assert!(KEPT.contains(&BINDING) && KEPT.contains(&TARGET_WORKER));
    let catalog = StageRegistry::builtin();
    let stock = catalog
        .filters()
        .chain(catalog.scorers())
        .chain(catalog.pickers());
    for name in stock {
        assert!(!KEPT.contains(&name) && !refuses_under(name), "{name}");
    }
}

#[test]
fn the_public_test_of_a_name_answers_yes_for_the_lists_names_alone() {
    for name in KEPT {
        assert!(refuses_under(name), "{name}");
        assert!(!refuses_under(&name.to_uppercase()), "{name} in capitals");
    }
    assert!(refuses_under(BINDING) && refuses_under(TARGET_WORKER));
    let near = [
        "Binding",
        "Target-Worker",
        "bindings",
        "bind",
        " binding",
        "binding ",
        "",
    ];
    for near in near {
        assert!(!refuses_under(near), "{near:?}");
    }
}

#[test]
fn a_name_that_differs_from_a_kept_one_by_case_is_named_as_any_other() {
    for way in 0..6 {
        let mut catalog = StageRegistry::builtin();
        let built = Arc::new(AtomicUsize::new(0));
        by_way(way, &mut catalog, "Binding", &built).expect("a free name");
        let (_, document, _) = naming(way, "Binding", false);
        let validated = document.validate_in(&catalog, &[]).map(|_| ());
        assert_eq!(validated, Ok(()), "way {way}");
    }
}

#[test]
fn a_kept_filter_behind_another_is_refused_at_its_own_index() {
    let mut catalog = StageRegistry::builtin();
    let built = Arc::new(AtomicUsize::new(0));
    by_way(0, &mut catalog, BINDING, &built).expect("the registry takes the name");
    let stock = FILTERS[0];
    let document = spec(&format!(
        r#"{{"filter":["{stock}","{BINDING}"],"score":["least-requests"],"pick":"best"}}"#
    ));
    let path = format!("profiles.p.filter[1].{BINDING}");
    assert_eq!(
        document.validate_in(&catalog, &[]).expect_err("refused"),
        kept_name(path, StageKind::Filter, BINDING)
    );
}

#[test]
fn a_kept_picker_that_reads_a_map_is_refused_for_its_name_under_null() {
    let mut catalog = StageRegistry::builtin();
    let built = Arc::new(AtomicUsize::new(0));
    by_way(5, &mut catalog, BINDING, &built).expect("the registry takes the name");
    let document = spec(&format!(
        r#"{{"score":["least-requests"],"pick":{{"{BINDING}":null}}}}"#
    ));
    let path = format!("profiles.p.pick.{BINDING}");
    assert_eq!(
        document.validate_in(&catalog, &[]).expect_err("refused"),
        kept_name(path, StageKind::Picker, BINDING)
    );
    assert_eq!(built.load(Ordering::Relaxed), 0, "no factory runs");
}

/// Every stage built by a plain or map factory must report the registered name.
#[test]
fn a_plain_factory_whose_later_build_answers_another_name_is_refused() {
    for way in [0, 2, 4] {
        let stock = [FILTERS[0], SCORERS[0], PICKERS[0]][way / 2];
        for later in [BINDING, stock, "another", "Turns"] {
            let mut catalog = StageRegistry::builtin();
            let turned = turning(way, &mut catalog, "turns", later);
            let (kind, bare, path) = naming(way, "turns", false);
            let standing = bare
                .validate_in(&catalog, &[])
                .expect("the factory answers its name");
            turned.store(true, Ordering::Relaxed);
            for written in [false, true] {
                let (_, document, _) = naming(way, "turns", written);
                assert_eq!(
                    document.validate_in(&catalog, &[]).expect_err("refused"),
                    misnamed(path.clone(), kind, "turns", later),
                    "{kind} then {later}, written {written}"
                );
            }
            assert!(pick(&standing).is_some(), "{kind} then {later}");
            turned.store(false, Ordering::Relaxed);
            let again = bare.validate_in(&catalog, &[]).map(|_| ());
            assert_eq!(again, Ok(()), "{kind} then {later}: its name again");
        }
    }
}

#[test]
fn a_build_behind_another_entry_that_answers_another_name_is_refused_at_its_own_index() {
    let mut catalog = StageRegistry::builtin();
    let filter = turning(0, &mut catalog, "sieve", "another");
    let scorer = turning(2, &mut catalog, "weigh", "another");
    let document =
        spec(r#"{"filter":["healthy","sieve"],"score":["least-requests","weigh"],"pick":"best"}"#);
    let validated = document.validate_in(&catalog, &[]).map(|_| ());
    assert_eq!(validated, Ok(()), "both answer their names");
    filter.store(true, Ordering::Relaxed);
    let path = "profiles.p.filter[1].sieve".to_string();
    assert_eq!(
        document.validate_in(&catalog, &[]).expect_err("refused"),
        misnamed(path, StageKind::Filter, "sieve", "another")
    );
    filter.store(false, Ordering::Relaxed);
    scorer.store(true, Ordering::Relaxed);
    let path = "profiles.p.score[1].weigh".to_string();
    assert_eq!(
        document.validate_in(&catalog, &[]).expect_err("refused"),
        misnamed(path, StageKind::Scorer, "weigh", "another")
    );
}

/// Read the count before asking the returned stage for its name, which adds another call.
fn handed_on<T: ?Sized, F>(
    found: Option<Found<T, F>>,
    name: impl FnOnce(&T) -> &'static str,
) -> Option<(usize, &'static str)> {
    match found {
        Some(Found::Built(stage)) => Some((ASKED.with(Cell::get), name(&stage))),
        _ => None,
    }
}

fn dropped_as<T: ?Sized, F>(found: Option<Found<T, F>>) -> Option<&'static str> {
    match found {
        Some(Found::Misnamed(said)) => Some(said),
        _ => None,
    }
}

#[test]
fn checking_for_the_cache_aware_sequence_builds_a_custom_scorer_once() {
    let mut catalog = StageRegistry::builtin();
    let built = Arc::new(AtomicUsize::new(0));
    by_way(2, &mut catalog, "counted", &built).expect("a free name");
    let before = built.load(Ordering::Relaxed);
    let document = spec(
        r#"{"score":["warmup-slice","prefix-affinity","kv-pressure","counted"],"pick":"best"}"#,
    );
    document.validate_in(&catalog, &[]).expect("valid profile");
    assert_eq!(built.load(Ordering::Relaxed) - before, 1);
}

/// Even a plain build discarded for a name mismatch gets one `name` call per lookup.
#[test]
fn the_lookup_asks_a_plain_factorys_build_its_name_once() {
    for way in [0, 2, 4] {
        let mut catalog = StageRegistry::builtin();
        let built = Arc::new(AtomicUsize::new(0));
        let builds = || built.load(Ordering::Relaxed);
        let calls = || ASKED.with(Cell::get);
        let before = calls();
        by_way(way, &mut catalog, "counted", &built).expect("a free name");
        let registered = (builds(), calls() - before);
        assert_eq!(registered, (1, 1), "way {way}: its registration");
        for lookups in 1..=3 {
            let before = calls();
            let handed = match way {
                0 => handed_on(catalog.find_filter("counted"), Filter::name),
                2 => handed_on(catalog.find_scorer("counted"), Scorer::name),
                _ => handed_on(catalog.find_picker("counted"), Picker::name),
            };
            let asked_once = Some((before + 1, "counted"));
            assert_eq!(handed, asked_once, "way {way}: lookup {lookups}");
            assert_eq!(calls(), before + 2, "way {way}: the case's call");
            assert_eq!(builds(), 1 + lookups, "way {way}: a build a lookup");
        }
        let turned = turning(way, &mut catalog, "turns", "another");
        turned.store(true, Ordering::Relaxed);
        let before = calls();
        let dropped = match way {
            0 => dropped_as(catalog.find_filter("turns")),
            2 => dropped_as(catalog.find_scorer("turns")),
            _ => dropped_as(catalog.find_picker("turns")),
        };
        assert_eq!(dropped, Some("another"), "way {way}: its other name");
        assert_eq!(calls(), before + 1, "way {way}: that build is asked once");
    }
}
