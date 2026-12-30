use super::*;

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

fn demanding(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    demands: Demands,
) -> (Result<(usize, usize), Unplaced>, usize) {
    demanding_by(engine, (prefills, decodes), ruled, demands, [None; 2], None)
}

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
    document.bindings[0].labels = vec!["tier=gold".to_owned()];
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

#[test]
fn a_request_held_to_places_of_a_list_keeps_the_rules_name() {
    let engine = in_no_order(true);
    let first: &[u32] = &[0];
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

#[test]
fn a_request_held_to_a_part_of_a_list_is_asked_no_decision_more() {
    let engine = in_no_order(true);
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
