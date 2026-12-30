use std::{cell::RefCell, collections::BTreeMap};

use serde_json::json;

use super::{
    super::pair::{
        asked_again::{in_turn, Gate, Reads},
        rows::{partners, stated, Answer, SATURATED},
        turns::{by_size, turn_about, LONG, SHORT},
    },
    *,
};
use crate::{
    document::spec::{Admission, BindingSpec, Match, PlanName, ProfileNames},
    engine::{
        framework::admission::booked::tests::booked as kept_bookings, in_process::pair::BUFFERS,
    },
};

fn turning() -> &'static InProcess {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

fn placed_under(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    placed_with(engine, three, item, None, refused, None)
}

fn placed_sized(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    tokens: Option<&[u32]>,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    placed_with(engine, three, item, tokens, refused, None)
}

fn placed_lending(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    refused: Option<WorkerId>,
    cell: Option<&RuleCell>,
) -> [usize; 2] {
    placed_with(engine, three, item, None, refused, cell)
}

fn placed_with(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    tokens: Option<&[u32]>,
    refused: Option<WorkerId>,
    cell: Option<&RuleCell>,
) -> [usize; 2] {
    let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused;
    let rule: Option<WorkerRule<'_>> = refused.is_some().then_some(&admits);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
    let request = PlaceRequest {
        admits: rule,
        admits_kept: cell,
        encode: item.then_some(items),
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode, encoders) = three.places(&placement);
    assert_eq!(encoders.len(), usize::from(item), "an encoder an item");
    [prefill, decode]
}

const KINDS: [(&str, bool); 2] = [("one item", true), ("no item", false)];

#[test]
fn a_ruled_encode_requests_turn_goes_among_the_workers_its_rule_takes() {
    for (kind, item) in KINDS {
        for list in 0..2 {
            for refused in 0..3 {
                let engine = turning();
                let three = Three::of([3, 3, 2], |_, _| false);
                let rule = Some(three.id(list, refused));
                let placed = || placed_under(engine, &three, item, rule);
                let case = format!("{kind}, list {list}, {refused} refused");
                holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
            }
        }
    }
}

#[test]
fn a_ruled_encode_request_takes_no_turn_of_the_list_its_rule_narrows() {
    for (kind, item) in KINDS {
        for list in 0..2 {
            for refused in 0..3 {
                let engine = turning();
                let three = Three::of([3, 3, 2], |_, _| false);
                let rule = three.id(list, refused);
                let placed =
                    |ruled: bool| placed_under(engine, &three, item, ruled.then_some(rule));
                let case = format!("{kind}, list {list}, {refused} refused");
                holds_no_turn_of_the_narrowed_list(&case, list, refused, placed);
            }
        }
    }
}

fn turning_by_size() -> &'static InProcess {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    by_size(&mut document);
    hosted(engine_of(&document))
}

#[test]
fn a_ruled_encode_request_is_held_ahead_where_its_facts_choose_its_binding() {
    for (kind, item) in KINDS {
        for (size, tokens) in [("long", LONG), ("short", SHORT)] {
            for list in 0..2 {
                for refused in 0..3 {
                    let engine = turning_by_size();
                    let three = Three::of([3, 3, 2], |_, _| false);
                    let rule = Some(three.id(list, refused));
                    let placed = || placed_sized(engine, &three, item, Some(tokens), rule);
                    let case = format!("{kind}, a {size} prompt, list {list}, {refused} refused");
                    holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
                }
            }
        }
    }
}

#[test]
fn a_ruled_encode_request_is_held_ahead_where_its_bindings_canary_takes_turns() {
    let stages = StageRegistry::builtin().following_first_decisions();
    let preset = "power_of_two";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    document.view.headers.insert(0, "x-canary".to_owned());
    let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
    let next = lent.profiles.remove("round_robin");
    let next = next.expect("the preset's profile");
    document.profiles.insert("next-prefill".into(), next);
    let sides = r#"{ "prefill": "next-prefill" }"#;
    let canary = format!(r#"{{ "profile": {sides}, "header": {{ "name": "x-canary" }} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let carried: &dyn HeaderRead = &[("x-canary", "on")];
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for (kind, item) in KINDS {
        let three = Three::of([3, 3, 2], |_, _| false);
        let first = three.id(0, 0);
        let admits = |worker: &dyn Worker| worker_id(worker) != first;
        let placed = |_| {
            let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
            let request = PlaceRequest {
                admits: Some(&admits),
                encode: item.then_some(items),
                headers: carried,
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
            };
            let placement = engine.place(&request).expect("a placement");
            three.places(&placement).0
        };
        let six: Vec<usize> = (0..6).map(placed).collect();
        assert!(turn_about(&six), "{kind}: {six:?}");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_whose_rule_takes_no_worker_of_a_list_takes_no_turn_of_either() {
    for (kind, item) in KINDS {
        for list in 0..2 {
            let engine = turning();
            let three = Three::of([3, 3, 2], |_, _| false);
            let none_of_it = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..3).all(|place| three.id(list, place) != id)
            };
            let keys = [Identity::plain("item")];
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let mut shares = [[0_usize; 3]; 2];
            for _ in 0..600 {
                for _ in 0..2 {
                    let [prefill, decode] = placed_under(engine, &three, item, None);
                    shares[0][prefill] += 1;
                    shares[1][decode] += 1;
                }
                let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
                let request = PlaceRequest {
                    admits: Some(&none_of_it),
                    encode: item.then_some(items),
                    ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
                };
                assert!(engine.place(&request).is_err(), "{kind}, list {list}");
            }
            assert_eq!(shares, [[400; 3]; 2], "{kind}, list {list}");
        }
    }
}

#[test]
fn a_request_a_stage_places_at_an_encode_requests_issue_is_decided_under_no_word() {
    use super::super::pair::turns::{
        on_a_thread_of_its_own, turn_about, turning_beside_an_issue_hook, AT_ISSUE,
    };
    for (kind, item) in KINDS {
        for before in [1, 2] {
            let (turns, faults) = on_a_thread_of_its_own(move || {
                let preset = "round_robin";
                let document = PolicySpec::epd_presets(preset, preset, preset);
                let engine = turning_beside_an_issue_hook(document.expect("the presets"));
                let three = Three::of([3, 3, 2], |_, _| false);
                let three: &'static Three = Box::leak(Box::new(three));
                let first = Some(three.id(0, 0));
                let held = move || placed_under(engine, three, false, first)[0];
                let mut turns: Vec<usize> = (0..before).map(|_| held()).collect();
                let at_issue: &'static Cell<Option<usize>> = Box::leak(Box::default());
                AT_ISSUE.set(Some(Box::new(move || at_issue.set(Some(held())))));
                let no_prefill = |worker: &dyn Worker| {
                    let id = worker_id(worker);
                    (0..3).all(|place| three.id(0, place) != id)
                };
                let keys = [Identity::plain("item")];
                let items = EncodeItems {
                    keys: &keys,
                    ..EncodeItems::default()
                };
                let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
                let nobody = PlaceRequest {
                    admits: Some(&no_prefill),
                    encode: item.then_some(items),
                    ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
                };
                assert!(engine.place(&nobody).is_err(), "nobody takes it");
                turns.extend(at_issue.get());
                turns.push(held());
                (turns, engine.faults())
            });
            let case = format!("{kind}, {before} ahead");
            assert_eq!(turns.len(), before + 2, "{case}: one at the issue");
            assert!(turn_about(&turns), "{case}: {turns:?}");
            assert_eq!(faults, 0, "{case}: no stage panicked");
        }
    }
}

#[test]
fn a_ruled_encode_request_that_lends_a_cell_takes_the_turns_it_took_with_none() {
    let narrowed = ["Some(Some(2))", "Some(None)"];
    for (kind, item) in KINDS {
        for list in 0..2 {
            for refused in 0..3 {
                let case = format!("{kind}, list {list}, {refused} refused");
                let (engine, cell) = (turning(), RuleCell::new());
                let three = Three::of([3, 3, 2], |_, _| false);
                let rule = Some(three.id(list, refused));
                let placed = || placed_lending(engine, &three, item, rule, Some(&cell));
                holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
                let (prefills, decodes) = (narrowed[list], narrowed[1 - list]);
                let kept = format!("RuleCell {{ prefills: {prefills}, decodes: {decodes} }}");
                assert_eq!(format!("{cell:?}"), kept, "{case}");

                let (engine, cell) = (turning(), RuleCell::new());
                let three = Three::of([3, 3, 2], |_, _| false);
                let rule = three.id(list, refused);
                let placed = |ruled: bool| {
                    let (rule, cell) = (ruled.then_some(rule), ruled.then_some(&cell));
                    placed_lending(engine, &three, item, rule, cell)
                };
                holds_no_turn_of_the_narrowed_list(&case, list, refused, placed);
            }
        }
    }
}

#[test]
fn an_encode_request_that_lends_a_cell_takes_no_turn_where_its_rule_takes_no_worker_of_a_list() {
    let words = [
        "RuleCell { prefills: Some(Some(0)), decodes: None }",
        "RuleCell { prefills: Some(None), decodes: Some(Some(0)) }",
    ];
    for (kind, item) in KINDS {
        for (list, kept) in words.into_iter().enumerate() {
            let (engine, cell) = (turning(), RuleCell::new());
            let three = Three::of([3, 3, 2], |_, _| false);
            let none_of_it = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..3).all(|place| three.id(list, place) != id)
            };
            let keys = [Identity::plain("item")];
            let items = EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            };
            let mut shares = [[0_usize; 3]; 2];
            for _ in 0..600 {
                for _ in 0..2 {
                    let [prefill, decode] = placed_under(engine, &three, item, None);
                    shares[0][prefill] += 1;
                    shares[1][decode] += 1;
                }
                let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
                let request = PlaceRequest {
                    admits: Some(&none_of_it),
                    admits_kept: Some(&cell),
                    encode: item.then_some(items),
                    ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
                };
                assert!(engine.place(&request).is_err(), "{kind}, list {list}");
            }
            assert_eq!(shares, [[400; 3]; 2], "{kind}, list {list}");
            assert_eq!(format!("{cell:?}"), kept, "{kind}, list {list}");
        }
    }
}

fn shedding(picks: &str) -> &'static InProcess {
    let mut document = PolicySpec::epd_presets(picks, picks, picks).expect("the presets");
    document.generation = 1;
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    hosted(engine_of(&document))
}

fn laid_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
) -> Result<[usize; 2], Unplaced> {
    asked_over(engine, lists, gates, true)
}

fn asked_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
    item: bool,
) -> Result<[usize; 2], Unplaced> {
    counted_over(engine, lists, gates, item).0
}

fn counted_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
    item: bool,
) -> (Result<[usize; 2], Unplaced>, usize) {
    counted_lending(engine, lists, gates, item, None)
}

fn counted_lending(
    engine: &'static InProcess,
    (prefills, decodes): (&str, &str),
    gates: &dyn PairAdmission,
    item: bool,
    cell: Option<&RuleCell>,
) -> (Result<[usize; 2], Unplaced>, usize) {
    let (prefills, decodes) = (stated(prefills), stated(decodes));
    let mut three = Three::of([prefills.len(), decodes.len(), 1], |_, _| false);
    three.partners = partners(&prefills, &decodes);
    let mut taken = Vec::new();
    for (list, workers) in [&prefills, &decodes].into_iter().enumerate() {
        for (at, worker) in workers.iter().enumerate() {
            worker.set(three.workers[list][at].as_ref());
            if worker.taken {
                taken.push(three.id(list, at));
            }
        }
    }
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let classes = vec![1; prefills.len()];
    let whole = three.lists((&[PLAIN], &classes));
    let lists = EncodeLists {
        pair: PairLists {
            admission: gates,
            ..whole.pair
        },
        ..whole
    };
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        admits_kept: cell,
        encode: item.then_some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let placed = engine.place(&request);
    let answer = placed.map(|placement| {
        let (prefill, decode, _) = three.places(&placement);
        [prefill, decode]
    });
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    (answer, asked.get())
}

#[test]
fn a_laid_encode_request_is_judged_among_the_rules_workers_where_it_is_held_ahead() {
    let (turns, keeps) = (shedding("round_robin"), shedding("power_of_two"));
    let doubt = ("o+", "o-x s+");
    let shed = |answer: Result<[usize; 2], Unplaced>| match answer {
        Err(Unplaced::Shed {
            reason,
            emptied_by,
            side,
            ..
        }) => (reason, emptied_by, side),
        other => panic!("a shed, and not {other:?}"),
    };
    let unready = (ShedReason::NoEndpoints, "healthy", Some(PairSide::Prefill));
    let limit = ("o- u+", "o+");
    let gates = Capacity(|prefill| prefill != 0);
    for engine in [turns, keeps] {
        assert_eq!(laid_over(engine, doubt, &Open), Ok([0, 1]));
        for item in [true, false] {
            let held = shed(asked_over(engine, limit, &gates, item));
            assert_eq!(held, unready);
        }
    }
}

#[test]
fn a_held_encode_requests_first_shed_and_wait_ask_its_rule_no_more() {
    let engine = shedding("round_robin");
    let said = |(answer, asks): (Result<[usize; 2], Unplaced>, usize)| -> (Answer, usize) {
        match answer {
            Err(Unplaced::Shed {
                reason, emptied_by, ..
            }) => ((reason, emptied_by), asks),
            other => panic!("a shed, and not {other:?}"),
        }
    };
    let full = Capacity(|_| false);
    for item in [true, false] {
        let shed = |lists| said(counted_over(engine, lists, &Open, item));
        assert_eq!(shed(("v+", "v+")), (SATURATED, 2), "item: {item}");
        assert_eq!(shed(("v+ v-", "o+")), (SATURATED, 3), "item: {item}");
        assert_eq!(shed(("v- v-", "o+")), (SATURATED, 2 + 2), "item: {item}");
        let waits = counted_over(engine, ("o+", "o+"), &full, item);
        assert_eq!(waits, (Err(Unplaced::PrefillsFull), 2), "item: {item}");
        // Filling the cell checks both lists once, as without a cell. On reuse, only debug
        // assertions check the rule again on both lists.
        let (shed_cell, wait_cell) = (RuleCell::new(), RuleCell::new());
        let looks = |ahead: usize| if cfg!(debug_assertions) { ahead } else { 0 };
        for asks in [3, looks(3)] {
            let lent = counted_lending(engine, ("v+ v-", "o+"), &Open, item, Some(&shed_cell));
            assert_eq!(said(lent), (SATURATED, asks), "item: {item}, a cell lent");
        }
        for asks in [2, looks(2)] {
            let lent = counted_lending(engine, ("o+", "o+"), &full, item, Some(&wait_cell));
            let held = (Err(Unplaced::PrefillsFull), asks);
            assert_eq!(lent, held, "item: {item}, a cell lent");
        }
    }
}

#[test]
fn a_nested_scored_encode_in_header_read_during_a_turnless_probe_keeps_its_scores() {
    let mut scored =
        PolicySpec::epd_presets("round_robin", "round_robin", "least_load").expect("presets");
    for profile in scored.profiles.values_mut() {
        profile.filter.clear();
    }
    let least_load_decode = scored.profiles["decode"].clone();
    let mut document =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    document.view.headers.push("x".into());
    document
        .profiles
        .insert("least_load_decode".into(), least_load_decode);
    let nested_binding = BindingSpec {
        matcher: Match {
            model: "nested-scored".to_owned(),
            ..Match::default()
        },
        plan: Some(PlanName::Epd),
        profile: Some(ProfileNames::Sides(BTreeMap::from([
            ("prefill".to_owned(), "prefill".to_owned()),
            ("decode".to_owned(), "least_load_decode".to_owned()),
            ("encode".to_owned(), "encode".to_owned()),
        ]))),
        ..document.bindings[0].clone()
    };
    document.bindings.insert(0, nested_binding);
    let engine = hosted(engine_of(&document));
    let outer = Three::of([2, 3, 1], |_, _| false);
    let inner = Three::of([1, 4, 1], |_, _| false);
    for worker in inner.workers[1].iter().take(3) {
        for _ in 0..20 {
            worker.increment_load();
        }
    }
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let prefills = [outer.id(0, 0), outer.id(0, 1)];
    let within = RefCell::new(Vec::new());
    for _ in 0..24 {
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if !prefills.contains(&worker_id(worker)) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let fired = Cell::new(false);
        let place_nested = || {
            if fired.replace(true) {
                return;
            }
            let mut lists = inner.lists((&[PLAIN], &[1]));
            lists.pair.decode_places = Some(&[0, 1, 2, 3]);
            let nested = PlaceRequest {
                encode: Some(items),
                ..PlaceRequest::of("nested-scored", WorkerLists::Encode(lists))
            };
            let placed = engine.place(&nested).expect("nested encode placement");
            within.borrow_mut().push(inner.places(&placed).1);
        };
        let reads = Reads(&place_nested);
        let lists = outer.lists((&[PLAIN], &[1, 1]));
        let request = PlaceRequest {
            headers: &reads,
            admits: Some(&rule),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let _ = engine.place(&request).expect("outer encode placement");
    }
    let within = within.into_inner();
    assert_eq!(
        within,
        vec![3; 24],
        "nested scored encode decodes: {within:?}"
    );
}

#[test]
fn a_nested_round_robin_encode_in_header_read_keeps_its_turn_and_outer_turnless_probe() {
    let mut document =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    document.view.headers.push("x".into());
    let engine = hosted(engine_of(&document));
    let outer = Three::of([2, 3, 1], |_, _| false);
    let inner = Three::of([1, 4, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let prefills = [outer.id(0, 0), outer.id(0, 1)];
    let rejected_decode = outer.id(1, 2);
    let unrestricted = || {
        let lists = outer.lists((&[PLAIN], &[1, 1]));
        let request = PlaceRequest {
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        outer
            .places(&engine.place(&request).expect("unrestricted"))
            .1
    };
    let inner_unrestricted = || {
        let lists = inner.lists((&[PLAIN], &[1]));
        let request = PlaceRequest {
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        inner
            .places(&engine.place(&request).expect("inner unrestricted"))
            .1
    };
    let before = unrestricted();
    let inner_before = inner_unrestricted();
    let mut inner_after = 0;
    let within = RefCell::new(Vec::new());
    let mut outer_taken = [0; 3];
    for i in 0..12 {
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            let id = worker_id(worker);
            if id == rejected_decode {
                return false;
            }
            if !prefills.contains(&id) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let fired = Cell::new(false);
        let place_nested = || {
            if fired.replace(true) {
                return;
            }
            let lists = inner.lists((&[PLAIN], &[1]));
            let nested = PlaceRequest {
                encode: Some(items),
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
            };
            let placed = engine.place(&nested).expect("nested encode placement");
            within.borrow_mut().push(inner.places(&placed).1);
        };
        let reads = Reads(&place_nested);
        let lists = outer.lists((&[PLAIN], &[1, 1]));
        let request = PlaceRequest {
            headers: &reads,
            admits: Some(&rule),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let placed = engine.place(&request).expect("outer encode placement");
        outer_taken[outer.places(&placed).1] += 1;
        if i == 0 {
            let after = unrestricted();
            assert_eq!(
                after,
                (before + 1) % 3,
                "outer encode probe advanced A/B/C rotation"
            );
            let first = within
                .borrow()
                .first()
                .copied()
                .expect("first nested encode placement");
            inner_after = inner_unrestricted();
            assert_eq!(
                first,
                (inner_before + 1) % 4,
                "nested encode pick broke inner rotation"
            );
            assert_eq!(
                inner_after,
                (inner_before + 2) % 4,
                "nested encode pick did not advance inner rotation"
            );
        }
    }
    let within = within.into_inner();
    assert_eq!(within.len(), 12, "nested encode placements: {within:?}");
    assert_eq!(
        within[1],
        (inner_after + 1) % 4,
        "nested encode turns diverged after bracket: {within:?}"
    );
    assert!(in_turn(&within[1..], 4), "nested encode turns: {within:?}");
    assert_eq!(outer_taken, [6, 6, 0]);
}

#[test]
fn a_nested_turnless_encode_probe_on_private_scratch_takes_no_rotation_turn() {
    let engine = turning();
    let host = Three::of([1, 1, 1], |_, _| false);
    let inner = Three::of([2, 3, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let unrestricted = || {
        let lists = inner.lists((&[PLAIN], &[1, 1]));
        let request = PlaceRequest {
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        inner
            .places(&engine.place(&request).expect("unrestricted"))
            .1
    };
    let before = unrestricted();
    let prefills = [inner.id(0, 0), inner.id(0, 1)];
    let rejected_decode = inner.id(1, 2);
    let saw_borrowed = Cell::new(false);
    let fired = Cell::new(false);
    let run_probe = || {
        if fired.replace(true) {
            return;
        }
        saw_borrowed.set(BUFFERS.with(|buffers| buffers.try_borrow_mut().is_err()));
        let checks = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            let id = worker_id(worker);
            if id == rejected_decode {
                return false;
            }
            if !prefills.contains(&id) {
                return true;
            }
            checks.set(checks.get() + 1);
            checks.get() > 5
        };
        let lists = inner.lists((&[PLAIN], &[1, 1]));
        let probe = PlaceRequest {
            admits: Some(&rule),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        let placed = engine.place(&probe).expect("nested encode probe");
        assert_ne!(inner.places(&placed).1, 2);
    };
    let gate = Gate(&run_probe);
    let whole = host.lists((&[PLAIN], &[1]));
    let lists = EncodeLists {
        pair: PairLists {
            admission: &gate,
            ..whole.pair
        },
        ..whole
    };
    let outer = PlaceRequest {
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let _ = engine.place(&outer).expect("outer encode placement");
    assert!(fired.get(), "nested encode probe ran");
    assert!(
        saw_borrowed.get(),
        "nested encode probe ran while BUFFERS borrowed"
    );
    let after = unrestricted();
    assert_eq!(
        after,
        (before + 1) % 3,
        "private-scratch encode probe advanced A/B/C rotation"
    );
}

#[test]
fn a_booked_turnless_encode_probe_takes_no_rotation_turn() {
    let mut document =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let admission: Admission = serde_json::from_value(json!({
        "share": 0.5,
        "load_limits": {
            "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_labels().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid document");
    let engine = hosted(InProcess::new(applied));
    let three = Three::of([2, 3, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let bookings = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted().expect("admission");
        kept_bookings(admitted)
    };
    let unrestricted = || {
        let lists = three.lists((&[PLAIN], &[1, 1]));
        let request = PlaceRequest {
            priority: -100,
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
        };
        three
            .places(&engine.place(&request).expect("unrestricted"))
            .1
    };
    let before = unrestricted();
    let prefills = [three.id(0, 0), three.id(0, 1)];
    let rejected_decode = three.id(1, 2);
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        let id = worker_id(worker);
        if id == rejected_decode {
            return false;
        }
        if !prefills.contains(&id) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 2
    };
    let lists = three.lists((&[PLAIN], &[1, 1]));
    let probe = PlaceRequest {
        priority: -100,
        admits: Some(&rule),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let placed = engine.place(&probe).expect("booked probe placement");
    assert_eq!(bookings(), 1, "probe kept a booking through decided_booked");
    assert_ne!(three.places(&placed).1, 2);
    drop(placed);
    assert_eq!(bookings(), 0, "dropping placement releases booking");
    let after = unrestricted();
    assert_eq!(
        after,
        (before + 1) % 3,
        "booked encode probe advanced A/B/C rotation"
    );
}
