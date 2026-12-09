//! The cases of an encode request's rule under a picker that takes turns:
//! the pair's own hold stands ahead of its first decision
//! ([`pair::Ahead`]), over the pair's two of the request's three lists,
//! with the item it carries or with none.

use super::{
    super::pair::{
        rows::{partners, stated, Answer, SATURATED},
        turns::{by_size, turn_about, LONG, SHORT},
    },
    *,
};

/// A fresh engine under the stock encode document of round robin on each
/// of its three sides.
fn turning() -> &'static InProcess {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// The places in its pair's two lists one request of `engine` is placed on
/// over `three`: a request that carries one item where `item` says so, and
/// one with its three lists alone otherwise. Its route's rule refuses the
/// worker `refused` and no other, where it names one.
fn placed_under(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    placed_with(engine, three, item, None, refused, None)
}

/// [`placed_under`] for a request whose prompt is `tokens`, where it states
/// one.
fn placed_sized(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    tokens: Option<&[u32]>,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    placed_with(engine, three, item, tokens, refused, None)
}

/// [`placed_under`] for a request that lends `cell` with its rule
/// ([`PlaceRequest::admits_kept`]), where its caller has one.
fn placed_lending(
    engine: &'static InProcess,
    three: &Three,
    item: bool,
    refused: Option<WorkerId>,
    cell: Option<&RuleCell>,
) -> [usize; 2] {
    placed_with(engine, three, item, None, refused, cell)
}

/// [`placed_under`] for a request whose prompt is `tokens`, where it states
/// one, and that lends `cell` with its rule, where its caller has one.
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

/// The kinds of an encode request, each by a name and whether it carries
/// an item: one with none is placed as its pair.
const KINDS: [(&str, bool); 2] = [("one item", true), ("no item", false)];

/// Under a rotation, an encode request that states a route's rule takes
/// its turn on each of its pair's two lists among the workers the rule
/// takes there, as a pair does, with an item or with none. Over three
/// prefills, three decodes and two encoders, whichever prefill or decode
/// the rule refuses: six such requests in a row go to that list's two
/// others turn about and to the other list's three in its order. 600 more
/// go 300 and 300 on the first list and 200, 200 and 200 on the second.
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

/// An encode request that states a route's rule takes no turn of the list
/// of its pair its rule refuses a worker of, as a pair takes none: the
/// requests with no rule keep that list's turns to themselves. On the
/// other list it takes the turn a request with no rule takes. Whichever
/// prefill or decode the rule refuses, 600 times two requests with no rule
/// and one ruled request: on the refused worker's list the first go 400,
/// 400 and 400 and the ruled ones 300 and 300.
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

/// [`turning`] under two bindings by a prompt's size, which name the same
/// three profiles ([`by_size`]): the model's first binding asks a fact of
/// the request.
fn turning_by_size() -> &'static InProcess {
    let preset = "round_robin";
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    by_size(&mut document);
    hosted(engine_of(&document))
}

/// An encode request that states a route's rule is held ahead where its
/// request's facts choose among its model's `epd` bindings, as a pair is,
/// with an item or with none: the hold is its pair's, and reads the
/// pickers of every pair binding the model's requests can take. Whichever
/// binding its prompt's size names and whichever prefill or decode the
/// rule refuses, the request takes its turn on each of its pair's two
/// lists among the workers the rule takes there.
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

/// The hold reads an `epd` binding's canary as it reads a pair binding's:
/// the canary is the request's pair's. Under a binding whose own pickers
/// keep no order and a canary whose prefill profile takes turns, a rule
/// that refuses the first of three prefills sends six requests the canary
/// takes to the two others turn about, with an item or with none.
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
    let canary = format!(r#"{{ "profiles": {sides}, "header": {{ "name": "x-canary" }} }}"#);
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

/// An encode request whose rule takes no worker of a list of its pair
/// takes no turn of either list, as a pair takes none, with an item or
/// with none. Run 600 times over three prefills, three decodes and two
/// encoders, two requests with no rule and then one whose rule takes no
/// prefill, or no decode: the requests with no rule go 400, 400 and 400 on
/// each list of the pair.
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

/// A request that a stage places on the thread at an issue is decided
/// under no word, where the issue is of the first decision of an encode
/// request nobody can take, with an item or with none: that decision gives
/// the word back with the thread's buffers too, as a pair's does. The
/// decode profile's picker hears the issue of a request whose rule takes
/// no prefill, and places a request with no item there, held to two of
/// three prefills. With one such held request ahead of the call and with
/// two, one at the issue and one behind the call, every held request goes
/// to the two prefills turn about, each round on a thread of its own.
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

/// An encode request that lends a cell with its rule
/// ([`RuleCell`]) takes the turns it took with none, with an item or with
/// none: the hold is its pair's, over the pair's two of its three lists.
/// Whichever prefill or decode the rule refuses, six such requests in a
/// row go to that list's two others turn about, and 600 more go 300 and
/// 300 on that list and 200, 200 and 200 on the other. The cell keeps
/// two places of the list the rule narrows and no list of the other. Run
/// 600 times with two requests of no rule ahead of each ruled one, the
/// requests with no rule keep the narrowed list's turns to themselves.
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

/// An encode request that lends a cell with its rule takes no turn of
/// either list of its pair where the rule takes no worker of one, as with
/// no cell, with an item or with none: the cell's word of the two lists is
/// the hold's. Run 600 times over three prefills, three decodes and two
/// encoders, two requests with no rule and then one whose rule takes no
/// prefill, or no decode: the requests with no rule go 400, 400 and 400 on
/// each list of the pair, and each ruled one is refused. The cell keeps no
/// place of the list the rule takes no worker of, and behind such prefills
/// the decodes are not asked.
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

/// A fresh engine under the stock encode document of the preset `picks` on
/// each of its three sides, under bindings that shed a list wholly over
/// its thresholds.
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

/// What `engine` answers an encode request of one item, for which the
/// encode pass is laid, over a row's two lists
/// ([`rows`](super::super::pair::rows)) and one open encoder: the places
/// of its pair, or the call's refusal. Its route's rule takes the workers
/// the row marks, and `gates` is its caller's admission of the prefills.
fn laid_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
) -> Result<[usize; 2], Unplaced> {
    asked_over(engine, lists, gates, true)
}

/// [`laid_over`] for a request that carries its one item where `item`
/// says so, and for one with its three lists alone otherwise: the pass is
/// laid for no such request, and it is its pair's alone.
fn asked_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
    item: bool,
) -> Result<[usize; 2], Unplaced> {
    counted_over(engine, lists, gates, item).0
}

/// [`asked_over`] beside the times the request's rule was asked of a
/// worker.
fn counted_over(
    engine: &'static InProcess,
    lists: (&str, &str),
    gates: &dyn PairAdmission,
    item: bool,
) -> (Result<[usize; 2], Unplaced>, usize) {
    counted_lending(engine, lists, gates, item, None)
}

/// [`counted_over`] for a request that lends `cell` with its rule
/// ([`PlaceRequest::admits_kept`]), where its caller has one. Each call
/// lays the row's lists anew, at the same places.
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

/// A request the encode pass is laid for is held ahead as any other, and
/// its first decision judges its lists among the rule's workers. It
/// answers there what a document that keeps no order answers one decision
/// later, behind its rule: the gateway's own answer in both states here.
///
/// Its shed with no endpoint. The one prefill's partner stands under a
/// liveness doubt beside an idle decode that pairs with no prefill, and
/// the rule refuses the idle decode. Over the whole lists the pair's
/// default crosses no doubt: under a document that keeps no order the
/// first decision sheds the request, and its rule is asked behind that
/// shed. Held to the rule's workers the default crosses the doubt, and
/// the request is placed on the two under both documents.
///
/// Its wait. The first prefill stands at its caller's admission limit and
/// the rule refuses it. The second, which the rule takes, is not ready.
/// Over the whole lists the first decision says the wait, and under a
/// document that keeps no order the rule is asked before the call waits.
/// Held to the rule's prefill, the request is shed with no endpoint under
/// the health stage, for the prefill side, under both documents. A
/// request with no item is its pair's alone, and is answered so too.
///
/// The gateway's own selection of an encode, prefill and decode set puts
/// its own rule of the pair in the request's filter's place, and its pair
/// selection narrows by that rule ahead of every judgment of a worker.
/// Run over these two states on main `943e7a38d`, that rule refusing the
/// idle decode and then the prefill at its limit, it places the first
/// request across the doubt and answers the second that it has no worker
/// for the prefill's role.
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
    // The first prefill is at its limit.
    let gates = Capacity(|prefill| prefill != 0);
    for engine in [turns, keeps] {
        assert_eq!(laid_over(engine, doubt, &Open), Ok([0, 1]));
        // With no item the request is its pair's alone.
        for item in [true, false] {
            let held = shed(asked_over(engine, limit, &gates, item));
            assert_eq!(held, unready);
        }
    }
}

/// An encode request held ahead to the workers its rule takes of both
/// lists keeps its first decision's shed and its wait, as a pair does
/// ([`pair::again`]): the rule is asked of each list once, ahead of that
/// decision, and no more. With one item the encode pass is laid, and the
/// request's own hold marks the call. With none the request is its
/// pair's alone.
///
/// Its shed. Every prefill stands over its thresholds, under bindings
/// that shed such a list. A rule that takes the one prefill and the one
/// decode is asked of the two. One that takes a prefill of two and the
/// decode is asked of the three. One that takes no prefill holds
/// nothing: it is asked of the two prefills ahead, and of the two again
/// behind the shed, as under a picker that keeps no order.
///
/// Its wait. The one prefill stands at its caller's admission limit
/// beside an open decode, and the rule takes both. It is asked of the
/// two ahead, and the first decision's wait answers the call.
///
/// With a cell lent beside its rule the call is marked by the cell's word
/// of the two lists, and its shed and its wait stand so too: for the
/// request that fills the cell, which asks the rule ahead as with none,
/// and for one that reads it. That one asks the rule of no worker, but in
/// a build with debug assertions, whose own check of the cell asks both
/// lists again.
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
    // Every prefill is at its limit.
    let full = Capacity(|_| false);
    for item in [true, false] {
        let shed = |lists| said(counted_over(engine, lists, &Open, item));
        assert_eq!(shed(("v+", "v+")), (SATURATED, 2), "item: {item}");
        assert_eq!(shed(("v+ v-", "o+")), (SATURATED, 3), "item: {item}");
        assert_eq!(shed(("v- v-", "o+")), (SATURATED, 2 + 2), "item: {item}");
        let waits = counted_over(engine, ("o+", "o+"), &full, item);
        assert_eq!(waits, (Err(Unplaced::PrefillsFull), 2), "item: {item}");
        // A cell for the shed and one for the wait, each lent by the
        // request that fills it and then by one that reads it.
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
