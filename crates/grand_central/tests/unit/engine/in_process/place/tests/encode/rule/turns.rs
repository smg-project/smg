//! For the lists here, `pair::Ahead` checks the route rule before the first decision if
//! any of the model's possible pair pickers takes turns, including a canary picker.
//! The hold covers prefill and decode with or without an item. Only items need an encode pass.
//! If the rule admits workers on both lists, a narrowed list rotates independently among
//! those workers and an unchanged list shares turns with unruled requests. If the rule
//! excludes a whole list, neither list spends a regular turn.

use super::{
    super::pair::{
        rows::{partners, stated, Answer, SATURATED},
        turns::{by_size, turn_about, LONG, SHORT},
    },
    *,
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

/// Returns prefill and decode positions. The optional rule excludes just `refused`.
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

/// Both size bindings share all three profiles.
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

/// Only the canary prefill picker keeps order here.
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

/// The first decision must return its thread buffers and clear its no-turn flag before
/// the decode picker's issue hook places another request on that thread.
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

/// The cell keeps positions only for the narrowed list.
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

/// The cell records zero places for whichever list the rule empties. When that list is the
/// prefills, decode is never checked.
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

/// Each call rebuilds the row at the same positions so a cell can be reused. The rule takes
/// workers marked `+` in `pair::rows`, `gates` controls prefill admission, and the count
/// tracks rule calls.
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

/// The gateway applies its pair rule before judging workers. Both cases must match the
/// gateway even when the engine checks the rule after the first decision.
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
    // In `doubt`, the idle, unpaired decode blocks fallback to the partner of uncertain
    // liveness. The unordered policy first sheds, then the rule excludes the idle decode.
    // In `limit`, that policy checks the rule before waiting on the full first prefill.
    // The rule excludes it, leaving only the unready prefill.
    let gates = Capacity(|prefill| prefill != 0);
    for engine in [turns, keeps] {
        assert_eq!(laid_over(engine, doubt, &Open), Ok([0, 1]));
        for item in [true, false] {
            let held = shed(asked_over(engine, limit, &gates, item));
            assert_eq!(held, unready);
        }
    }
}

/// A hold on both lists makes the first shed or wait final. If the rule rejects both
/// prefills here, there is no hold and the shed triggers a second check of both prefills.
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
