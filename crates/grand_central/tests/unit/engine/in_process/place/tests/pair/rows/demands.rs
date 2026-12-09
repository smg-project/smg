//! A hard demand, and a hold to a list's places: the workers a rule is
//! asked among, the rule's name kept and the decisions asked.

use super::*;

/// `list` published with what each worker states for a demand: the
/// runtime 2, a window of two tokens and that it takes images, but for
/// the worker at `other`, which states the runtime 1 and a window of one
/// token, and takes no image.
fn stating(list: &Arc<[Arc<dyn Worker>]>, other: Option<usize>) -> PublishedList {
    let other = other.map(|at| Arc::clone(&list[at]));
    PublishedList::with_facts(Arc::clone(list), |worker| {
        let apart = other
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(worker, other));
        let mut facts = FixedFacts {
            vision: !apart,
            ..FixedFacts::default()
        };
        facts.demands.runtime = if apart { 1 } else { 2 };
        facts.demands.window = if apart { 1 } else { 2 };
        facts
    })
}

/// What `engine` answers a pair's request that states `demands` over a
/// row's two lists, and the times the request's rule was asked: the
/// places of the pair it is placed on, or the call's whole answer. Every
/// worker meets the demands a case here states, but for the one of each
/// list at its place of `other` ([`stating`]). A standing veto
/// of the lists' host and its hold stand beside each list, as a row
/// states them. The request lends `cell` beside its rule, where it has
/// one.
fn demanding_by(
    engine: &'static InProcess,
    lists: (&str, &str),
    ruled: bool,
    demands: Demands,
    other: [Option<usize>; 2],
    cell: Option<&RuleCell>,
) -> (Result<(usize, usize), Unplaced>, usize) {
    demanding_nth(engine, lists, ruled, demands, other, cell, 1)
}

/// [`demanding_by`], for the answer of the request's `nth` call over the
/// same two lists, and the times that call asked the rule. Each call
/// ahead of it is answered, and its placement dropped. A first call's
/// decision makes the lists' records, so a later call finds them
/// standing.
fn demanding_nth(
    engine: &'static InProcess,
    (prefills, decodes): (&str, &str),
    ruled: bool,
    demands: Demands,
    other: [Option<usize>; 2],
    cell: Option<&RuleCell>,
    nth: usize,
) -> (Result<(usize, usize), Unplaced>, usize) {
    let (prefills, decodes) = (stated(prefills), stated(decodes));
    let mut lists = Lists::of(prefills.len(), decodes.len());
    lists.published = [
        stating(&lists.prefills, other[0]),
        stating(&lists.decodes, other[1]),
    ];
    let classes = partners(&prefills, &decodes);
    let (prefill_stalled, decode_stalled) = (masked(&prefills), masked(&decodes));
    let (prefill_held, decode_held) = (holds(&prefills), holds(&decodes));
    let pair = PairLists {
        prefill_stalled: &prefill_stalled,
        prefill_held: &prefill_held,
        decode_stalled: &decode_stalled,
        decode_held: &decode_held,
        ..lists.under(&classes, &Open)
    };
    let mut taken = Vec::new();
    for (at, worker) in prefills.iter().enumerate() {
        worker.set(lists.prefills[at].as_ref());
        if worker.taken {
            taken.push(lists.prefill_id(at));
        }
    }
    for (at, worker) in decodes.iter().enumerate() {
        worker.set(lists.decodes[at].as_ref());
        if worker.taken {
            taken.push(lists.decode_id(at));
        }
    }
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        admits: if ruled { Some(&admits) } else { None },
        admits_kept: cell,
        demands,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut placed = engine.place(&request);
    for _ in 1..nth {
        drop(placed);
        asked.set(0);
        placed = engine.place(&request);
    }
    (
        placed.map(|placement| lists.places(&placement)),
        asked.get(),
    )
}

/// [`demanding_by`] over lists every worker of which meets the demands,
/// for a request that lends no cell.
fn demanding(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    demands: Demands,
) -> (Result<(usize, usize), Unplaced>, usize) {
    demanding_by(engine, (prefills, decodes), ruled, demands, [None; 2], None)
}

/// A call's shed with its side.
fn sided(placed: Result<(usize, usize), Unplaced>) -> (Answer, Option<PairSide>) {
    match placed {
        Err(Unplaced::Shed {
            reason,
            emptied_by,
            side,
            ..
        }) => ((reason, emptied_by), side),
        other => panic!("a shed, and not {other:?}"),
    }
}

/// A pair's own request that states a hard demand every worker meets is
/// answered as one that states none. Its decision is handed both lists
/// whole, says no part and asks its one question, and the call acts on
/// that decision's word of a list. Every row holds its whole answer, the
/// shed's side too, under a document neither of whose pickers takes turns
/// and under one whose pickers do, and under either word of the binding.
/// Under a binding that sheds the rule is called as often. Under pickers
/// that take turns a ruled row keeps that answer with a cell lent beside
/// its rule, at the request that fills the cell and at the one that reads
/// it.
///
/// The gateway's own pair selection judges the workers on a request's
/// wire, narrowed by its filter (`admitted_pool` in
/// `model_gateway/src/routers/common/placement.rs`). Where every worker is
/// on the wire those are the workers it judges for a request with no wire.
#[test]
fn every_row_is_answered_alike_behind_a_hard_demand_every_worker_meets() {
    let none = Demands::default();
    let wire = Demands { runtime: 2, ..none };
    for sheds in [true, false] {
        for (turns, engine) in [(false, in_no_order(sheds)), (true, round_robin(sheds))] {
            for row in &ROWS {
                let ruled = row.kind != Kind::Unruled;
                let lists = (row.prefills, row.decodes);
                let asked = |demands: Demands, cell: Option<&RuleCell>| {
                    demanding_by(engine, lists, ruled, demands, [None; 2], cell)
                };
                let (said, calls) = asked(none, None);
                let (answered, called) = asked(wire, None);
                let name = format!("{}; sheds: {sheds}; turns: {turns}", row.name);
                assert_eq!(answered.err(), said.err(), "{name}");
                if sheds {
                    assert_eq!(called, calls, "{name}: the rule's calls");
                }
                if !(turns && ruled) {
                    continue;
                }
                let cell = RuleCell::new();
                for request in ["fills", "reads"] {
                    let (answered, _) = asked(wire, Some(&cell));
                    assert_eq!(
                        answered.err(),
                        said.err(),
                        "{name}; the request that {request}"
                    );
                }
            }
            assert_eq!((engine.faults(), engine.unheard()), (0, 0));
        }
    }
}

/// A pair's own request that states a hard demand every worker meets is
/// answered as one that states none once its lists' records stand, too.
/// Its hold then reads the two lists' entries, walks no list, and holds
/// the request by the lines of one that states no demand (`both_meet`).
/// Both pickers take turns. Every ruled row holds its whole answer at a
/// second call over the same lists, under either word of the binding, and
/// under a binding that sheds its rule is called as often there. With a
/// cell lent beside the rule the first call fills the cell, and the
/// second reads it as a request that states no demand reads it.
#[test]
fn every_row_is_answered_alike_behind_such_a_demand_once_its_lists_were_read() {
    let none = Demands::default();
    let wire = Demands { runtime: 2, ..none };
    for sheds in [true, false] {
        let engine = round_robin(sheds);
        for row in ROWS.iter().filter(|row| row.kind != Kind::Unruled) {
            let lists = (row.prefills, row.decodes);
            let second = |demands: Demands, cell: Option<&RuleCell>| {
                demanding_nth(engine, lists, true, demands, [None; 2], cell, 2)
            };
            let (said, calls) = second(none, None);
            let (answered, called) = second(wire, None);
            let name = format!("{}; sheds: {sheds}", row.name);
            assert_eq!(answered.err(), said.err(), "{name}");
            if sheds {
                assert_eq!(called, calls, "{name}: the rule's calls");
            }
            let cell = RuleCell::new();
            let (answered, _) = second(wire, Some(&cell));
            assert_eq!(answered.err(), said.err(), "{name}; behind a cell");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A pair's own request that states a hard demand has its rule asked, and
/// its shed judged, among the workers that meet the demand. Its decision
/// is handed those workers and asks its one question among them, and the
/// call acts on that decision's word of a list. Three states, each under
/// a document neither of whose pickers takes turns and under one whose
/// pickers do.
///
/// A rule that takes a decode the demand leaves out, under each of three
/// demands: a pinned runtime, an input window of two tokens, an image
/// need. The prefill and the second decode meet the demand, and the first
/// decode does not. The second decode is over its thresholds. The rule
/// takes the prefill and the first decode, and refuses the second. The
/// decision counted the one decode that meets the demand, and shed the
/// request over the decodes. Among the workers that meet the demand the
/// rule takes the prefill and no decode, and that prefill can take the
/// request: the shed stands, for the decode side. The rule is asked of
/// the prefill and of the second decode: once behind the decision, and
/// once more ahead of it under pickers that take turns, where it holds
/// nothing ([`Ahead::of`]). With a cell lent the hold cuts the cell's
/// word of each list by those workers, and both requests are answered
/// alike. With no demand the rule's pair is placed. A pair's own request
/// carries no item, so each of the three holds its sides, the media's
/// part too: the call asks its rule of the workers the decision is
/// handed.
///
/// Under the pinned runtime the gateway's own pair selection finds no
/// decode that its wire and its filter both take, judges the decodes on
/// the wire, and sheds for overload, for the decode's role
/// (`admitted_pool` and `pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`): run over this state
/// on main `60525153f`. Before a rule was asked among the workers that
/// meet a demand, it took the decode off the wire here, and the decision
/// held to that decode gave the demand's refusal: no endpoint.
///
/// A pinned runtime, and a rule that takes a prefill off it alone. The
/// first prefill and the decode state the runtime, and the second prefill
/// states another. The decode is over its thresholds. The decision shed
/// the request over the decodes. Among the workers that meet the demand
/// the rule takes no prefill, so that shed does not stand: the request is
/// shed with no endpoint under the rule's name, for no side. That
/// selection judges the prefills on the wire, and answers that it has no
/// worker: run over this state on that main too. With no demand the shed
/// stands, for the decode side: the rule's prefill can take the request.
///
/// An input window of two tokens. The first prefill holds it and is over
/// its thresholds, the second holds one token and is open, and the rule
/// takes the decode alone. The decision counted the first prefill alone
/// and shed over the prefills, and the rule takes no prefill: that shed
/// stands, for the prefill side. A host of its own whose hard demand is
/// no wire is answered by this rule: the workers that meet the demand are
/// its list. The gateway states no window to the engine. Its own
/// selection holds a window in its filter (`pd_pair_selection` in
/// `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`):
/// where the filter takes nobody it judges both prefills, and answers
/// that it has no worker. That is read from its lines and not run. With
/// no demand a first decision picks the second prefill, and the request
/// is shed under the rule's name.
#[test]
fn a_pairs_rule_is_asked_among_the_workers_that_meet_its_hard_demand() {
    let none = Demands::default();
    let wire = Demands { runtime: 2, ..none };
    let two_tokens = Demands {
        input_window: 2,
        ..none
    };
    let seeing = Demands {
        vision: true,
        ..none
    };
    let (prefill, decode) = (Some(PairSide::Prefill), Some(PairSide::Decode));
    for (engine, ahead) in [(in_no_order(true), 0), (round_robin(true), 2)] {
        // The rule takes a decode that the demand leaves out.
        let off = |demands: Demands, cell: Option<&RuleCell>| {
            demanding_by(
                engine,
                ("o+", "o+ v-"),
                true,
                demands,
                [None, Some(0)],
                cell,
            )
        };
        let kinds = [
            ("a runtime", wire),
            ("a window", two_tokens),
            ("images", seeing),
        ];
        for (kind, demands) in kinds {
            let (answered, asked) = off(demands, None);
            assert_eq!(
                (sided(answered), asked),
                ((SATURATED, decode), ahead + 2),
                "{kind}"
            );
            let cell = RuleCell::new();
            for request in ["fills", "reads"] {
                let (answered, _) = off(demands, Some(&cell));
                let name = format!("{kind}; the request that {request}");
                assert_eq!(sided(answered), (SATURATED, decode), "{name}");
            }
        }
        assert_eq!(
            off(none, None).0.ok(),
            Some((0, 0)),
            "no demand: the rule's pair"
        );
        // The rule takes a prefill off the wire alone.
        let alone = |demands: Demands| {
            let other = [Some(1), None];
            sided(demanding_by(engine, ("o- o+", "v-"), true, demands, other, None).0)
        };
        assert_eq!(alone(wire), (ADMITS, None));
        assert_eq!(
            alone(none),
            (SATURATED, decode),
            "no demand: the shed stands"
        );
        // An input window that the second prefill does not hold.
        let window = |demands: Demands| {
            let other = [Some(1), None];
            sided(demanding_by(engine, ("v- o-", "o+"), true, demands, other, None).0)
        };
        assert_eq!(window(two_tokens), (SATURATED, prefill));
        assert_eq!(
            window(none),
            (ADMITS, None),
            "no demand: a decision that picks"
        );
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A limit of a pair's own request that states a hard demand: where no
/// pair stands among the workers that meet the demand and one stands
/// among those it left out, the request has no endpoint. The first
/// prefill and the second decode state the runtime, and each pairs with
/// nobody. The second prefill and the first decode state another, and
/// pair with each other. Both prefills are over their thresholds. The
/// decision is handed the first prefill and the second decode: no
/// prefill of them pairs with a decode, and its shed under `partnered`
/// answers the call, for the prefill side, with a rule that takes every
/// worker and with none.
///
/// The gateway's own pair selection asks the pairing of its pools whole
/// and finds the pair off the wire. It holds no prefill that pairs with
/// no decode, so it has none on the wire: it judges the prefills that
/// pair, all of them, and sheds for overload, for the prefill's role
/// (`pair_pass` and `admitted_pool` in
/// `model_gateway/src/routers/common/placement.rs`): run over this state
/// on main `60525153f`. Before a pair's decision asked its question
/// behind a demand the engine shed this request as saturated: the
/// overload veto left its pass nobody, and the two agreed by that
/// stage's name alone. The limit ends where the pairing of the lists
/// whole is asked ahead of the demand's cut.
#[test]
fn a_demand_that_leaves_no_pair_has_no_endpoint_beside_a_pair_it_left_out() {
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    for engine in [in_no_order(true), round_robin(true)] {
        for ruled in [true, false] {
            let other = [Some(1), Some(0)];
            let lists = ("v+x w+", "s+ s+x");
            let (answered, _) = demanding_by(engine, lists, ruled, wire, other, None);
            let name = format!("ruled: {ruled}");
            assert_eq!(
                sided(answered),
                (PARTNERED, Some(PairSide::Prefill)),
                "{name}"
            );
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// A fault of the walk that finds the workers that meet a demand, at the
/// hold of a picker that takes turns, answers the call as the decision
/// behind the hold would, and is counted once. Over one prefill and one
/// decode, the prefills are lent on an empty cell with facts of another
/// count than their workers: a read that fills a list's cell holds the
/// facts lent with it to one a worker, and refuses the list. A request
/// that states a rule and no demand runs no walk at its hold: its rule is
/// asked of both workers, its first decision is refused the list, and the
/// fault is counted. One that states a pinned runtime too is answered
/// the same fault by the hold's walk, ahead of its rule: one fault more
/// is counted, and no decision is refused the list a second time.
///
/// The refusal is the engine's word to a host that lends it a list
/// ([`LentList::facts`]): the classic router's pair selection takes no
/// lent list, so the case answers as no line of it.
#[test]
fn a_fault_of_the_walk_at_the_hold_answers_the_call_and_is_counted_once() {
    use crate::engine::in_process::lists::ListCell;

    let engine = round_robin(true);
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let cell = ListCell::default();
    let short: [FixedFacts; 0] = [];
    let asked = Cell::new(0);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    // What a ruled request is answered over the prefills lent wrong, the
    // faults the engine has counted by then, and the rule's calls.
    let answered = |demands: Demands| {
        let prefill = LentList {
            workers: &lists.prefills,
            cell: &cell,
            facts: Some(&short),
        };
        let pair = PairLists {
            prefill,
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        asked.set(0);
        (engine.place(&request).err(), engine.faults(), asked.get())
    };
    let none = Demands::default();
    let faulted = || Some(Unplaced::Refused(DecisionRefused::Faulted));
    assert_eq!(answered(none), (faulted(), 1, 2), "no demand: the decision");
    let wire = Demands { runtime: 2, ..none };
    assert_eq!(answered(wire), (faulted(), 2, 0), "the hold's walk, once");
}

/// A pair on the labels' road that states a hard demand is answered as on
/// the plain road: the door says no part on either, and the call cannot
/// tell the two apart. Under pickers that take turns and a binding that
/// sheds, every worker carries the binding's labels, and the lists are
/// those of the first state above under a pinned runtime: the rule takes
/// the prefill and a decode off the runtime, and the one decode on it is
/// over its thresholds. Under a binding that holds its workers to the
/// labels, and under one that lists none, the request is shed as
/// saturated for the decode side, and its rule is called as often.
#[test]
fn a_labelled_pair_that_states_a_hard_demand_is_answered_as_on_the_plain_road() {
    use super::super::named::carrying;

    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.view.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let catalog = StageRegistry::builtin().holding_labels();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let labelled = hosted(InProcess::new(applied.expect("the document validates")));
    let answered = |engine: &'static InProcess| {
        let mut lists = carrying([&[true], &[true, true]]);
        lists.published = [
            stating(&lists.prefills, None),
            stating(&lists.decodes, Some(0)),
        ];
        let classes = lists.every();
        lists.decodes[1].set_overloaded(true);
        let taken = [lists.prefill_id(0), lists.decode_id(0)];
        let asked = Cell::new(0);
        let admits = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            taken.contains(&worker_id(worker))
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            demands: wire,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placed = engine.place(&request);
        let placed = placed.map(|placement| lists.places(&placement));
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
        (sided(placed), asked.get())
    };
    let plain = answered(round_robin(true));
    assert_eq!(plain, ((SATURATED, Some(PairSide::Decode)), 4));
    assert_eq!(answered(labelled), plain, "the labels' road");
}

/// Under a picker that takes turns a request that states a hard demand
/// is held ahead as any other: its rule is asked among the workers that
/// meet the demand, and its first decision is handed the rule's places.
/// The prefill's one partner stands under a liveness doubt beside an idle
/// decode that pairs with nobody, and every worker meets the demand. The
/// rule takes the prefill and its partner under the doubt, and refuses
/// the idle decode. Among the rule's workers the pair's default crosses
/// the doubt, and the request is placed on the two: the rule was asked of
/// the three workers, then of the pick's two. Under a document that keeps
/// no order the first decision sheds the request for the decode side, the
/// rule is asked behind that shed, and the next decision places the same
/// pair.
///
/// The gateway's own pair selection holds a request to its wire and to its
/// route's filter together, ahead of every judgment of a worker (the
/// `admitted` test of `pair_pass` in
/// `model_gateway/src/routers/common/placement.rs`), and its fallback
/// pairs the two. Run over this state on main `943e7a38d`, it places the
/// request on the prefill and the decode under the doubt.
#[test]
fn a_hard_demand_is_judged_among_the_rules_workers_where_the_rule_is_asked_ahead() {
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let (placed, asked) = demanding(round_robin(true), "o+", "o-x s+", true, wire);
    assert_eq!((placed.ok(), asked), (Some((0, 1)), 5));
    let (placed, asked) = demanding(in_no_order(true), "o+", "o-x s+", true, wire);
    assert_eq!(
        placed.ok(),
        Some((0, 1)),
        "no order: the rule's pair across a doubt"
    );
    assert!(asked > 0, "the rule is asked");
}

/// A request whose host holds it to places of the prefills or of the
/// decodes keeps the rule's name where its rule takes no worker of a
/// list: the places hand the decision a part of that list, the workers
/// at them, and the call acts on no word of the prefills or the decodes
/// for such a request. Two states, each answered as before a shed stood
/// behind a rule.
///
/// The prefills' places. The first prefill is over its thresholds and is
/// the one place stated, and the rule takes no prefill. The decision
/// counts that prefill alone and says the prefills: the framework's own
/// case of a count at the request's places holds that word. The request
/// is shed under the rule's name with the second prefill under its
/// thresholds, and with it over them too. With no places stated and both
/// prefills over their thresholds the shed stands.
///
/// The decodes' places. The first decode is over its thresholds and is the
/// one place stated, and the rule takes the prefill and no decode. The
/// decision counts that decode alone and says the decodes, and the rule's
/// prefill can take the request. The three answers are as the prefills'.
///
/// The gateway's own selection states no places
/// (`model_gateway/src/routers/common/placement.rs:2511-2515`, on main
/// `56773d28d`). Held to such a part by its filter, it would judge the
/// list whole where the filter takes nobody (`admitted_pool`,
/// `:1831-1852`): it has no worker where the worker outside the places is
/// under its thresholds, and sheds for overload where that one is over
/// them too. That is read from its lines and not run.
#[test]
fn a_request_held_to_places_of_a_list_keeps_the_rules_name() {
    let engine = in_no_order(true);
    // The one place a list's host states: its first.
    let first: &[u32] = &[0];
    // The prefills: the first is over its thresholds, and the rule takes
    // no prefill.
    let prefills = |held: bool, other_over: bool| {
        let lists = Lists::of(2, 1);
        let classes = lists.every();
        lists.prefills[0].set_overloaded(true);
        lists.prefills[1].set_overloaded(other_over);
        let admits = |worker: &dyn Worker| worker_id(worker) == lists.decode_id(0);
        let pair = PairLists {
            prefill_places: held.then_some(first),
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        shed_of(engine.place(&request))
    };
    assert_eq!(prefills(true, false), ADMITS);
    assert_eq!(prefills(true, true), ADMITS, "the list wholly over");
    assert_eq!(prefills(false, true), SATURATED, "no places: the shed");
    // The decodes: the first is over its thresholds, and the rule takes
    // the prefill and no decode.
    let decodes = |held: bool, other_over: bool| {
        let lists = Lists::of(1, 2);
        let classes = lists.every();
        lists.decodes[0].set_overloaded(true);
        lists.decodes[1].set_overloaded(other_over);
        let admits = |worker: &dyn Worker| worker_id(worker) == lists.prefill_id(0);
        let pair = PairLists {
            decode_places: held.then_some(first),
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        shed_of(engine.place(&request))
    };
    assert_eq!(decodes(true, false), ADMITS);
    assert_eq!(decodes(true, true), ADMITS, "the list wholly over");
    assert_eq!(decodes(false, true), SATURATED, "no places: the shed");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A request held to a part of a list is asked no decision more for its
/// rule's prefills: the answer stays under the rule's name. The first
/// prefill is open and the second over its thresholds; the rule takes the
/// second alone, and no decode. The first decision picks the first
/// prefill, which the rule refuses. Where the host states places of the
/// prefills, every one of them here, the call judges no list for such a
/// request, as behind a first shed as saturated. With no places stated,
/// one decision more is held to the rule's prefill and sheds the request
/// as saturated.
///
/// The gateway's own selection states no places: it holds such a need in
/// its filter.
#[test]
fn a_request_held_to_a_part_of_a_list_is_asked_no_decision_more() {
    let engine = in_no_order(true);
    // The places a list's host states: every one.
    let every: &[u32] = &[0, 1];
    let asked = |held: bool| {
        let lists = Lists::of(2, 1);
        let classes = lists.every();
        lists.prefills[1].set_overloaded(true);
        let admits = |worker: &dyn Worker| worker_id(worker) == lists.prefill_id(1);
        let pair = PairLists {
            prefill_places: held.then_some(every),
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        shed_of(engine.place(&request))
    };
    assert_eq!(asked(true), ADMITS);
    assert_eq!(asked(false), SATURATED, "no places: one decision more");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
