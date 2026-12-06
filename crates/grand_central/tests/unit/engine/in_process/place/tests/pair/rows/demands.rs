//! A hard demand, or a hold to a list's places: the rule's name kept and the
//! decisions asked.

use super::*;

/// `list` published with what each worker states for a demand: the
/// runtime 2 and a window of two tokens, but for the worker at `other`,
/// which states the runtime 1 and a window of one token.
fn stating(list: &Arc<[Arc<dyn Worker>]>, other: Option<usize>) -> PublishedList {
    let other = other.map(|at| Arc::clone(&list[at]));
    PublishedList::with_facts(Arc::clone(list), |worker| {
        let apart = other
            .as_ref()
            .is_some_and(|other| Arc::ptr_eq(worker, other));
        let mut facts = FixedFacts::default();
        facts.demands.runtime = if apart { 1 } else { 2 };
        facts.demands.window = if apart { 1 } else { 2 };
        facts
    })
}

/// What `engine` answers a pair's request that states `demands` over a
/// row's two lists, every worker of which states the runtime 2 and a
/// window of two tokens ([`stating`]), and the times the request's rule
/// was asked: the places of the pair it is placed on, or the call's whole
/// answer.
fn demanding(
    engine: &'static InProcess,
    prefills: &str,
    decodes: &str,
    ruled: bool,
    demands: Demands,
) -> (Result<(usize, usize), Unplaced>, usize) {
    let (prefills, decodes) = (stated(prefills), stated(decodes));
    let mut lists = Lists::of(prefills.len(), decodes.len());
    lists.published = [
        stating(&lists.prefills, None),
        stating(&lists.decodes, None),
    ];
    let classes = partners(&prefills, &decodes);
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
        demands,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = engine.place(&request);
    (
        placed.map(|placement| lists.places(&placement)),
        asked.get(),
    )
}

/// A request that states a hard demand keeps the rule's name where its
/// rule takes no worker of a list: a demand hands the decision a part of
/// each list, the workers that meet it, and the call acts on no word of
/// the prefills or the decodes for such a request. Two states, each
/// answered as before a shed stood behind a rule.
///
/// A pinned runtime. The first prefill and the decode state it, and the
/// second prefill states another. The decode is over its thresholds, and
/// the rule takes the second prefill alone. The decision counted the
/// decode list and said it, and the rule's one prefill is no worker of
/// the request's. The gateway's own selection finds no prefill that its
/// wire and its filter both take, judges the prefills on the wire, and
/// answers that it has no worker
/// (`model_gateway/src/routers/common/placement.rs:2866-2884`,
/// `admitted_pool` at `:1831-1852`, on main `56773d28d`).
///
/// An input window of two tokens. The first prefill holds it and is over
/// its thresholds, the second holds one token and is open, and the rule
/// takes no prefill. The decision counted the first prefill alone and
/// said the prefills. The gateway's own selection holds a window in its
/// filter
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:2492-2526`,
/// on main `9bfcf9bd2`): where the filter takes nobody it judges both
/// prefills, and answers that it has no worker.
///
/// What that selection answers in the two states was read from those
/// lines and not run. With no demand the first state's shed stands, and
/// the second's lists are answered by a first decision that picks.
#[test]
fn a_request_that_states_a_hard_demand_keeps_the_rules_name() {
    let engine = in_no_order(true);
    let none = Demands::default();
    // A pinned runtime: the second prefill is off it, and the rule takes
    // that prefill alone.
    let wire = |demands: Demands| {
        let mut lists = Lists::of(2, 1);
        lists.published = [
            stating(&lists.prefills, Some(1)),
            stating(&lists.decodes, None),
        ];
        let classes = lists.every();
        lists.decodes[0].set_overloaded(true);
        let admits = |worker: &dyn Worker| worker_id(worker) == lists.prefill_id(1);
        let request = PlaceRequest {
            admits: Some(&admits),
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        shed_of(engine.place(&request))
    };
    assert_eq!(wire(Demands { runtime: 2, ..none }), ADMITS);
    assert_eq!(wire(none), SATURATED, "no demand: the shed stands");
    // An input window: the second prefill does not hold it, and the rule
    // takes no prefill.
    let window = |demands: Demands| {
        let mut lists = Lists::of(2, 1);
        lists.published = [
            stating(&lists.prefills, Some(1)),
            stating(&lists.decodes, None),
        ];
        let classes = lists.every();
        lists.prefills[0].set_overloaded(true);
        let admits = |worker: &dyn Worker| worker_id(worker) == lists.decode_id(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            demands,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        shed_of(engine.place(&request))
    };
    let two_tokens = Demands {
        input_window: 2,
        ..none
    };
    assert_eq!(window(two_tokens), ADMITS);
    assert_eq!(
        window(none),
        ADMITS,
        "no demand: a first decision that picks"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A request that states a hard demand is answered as it was before a
/// pair's decision asked its one question. The demand hands the decision
/// a part of each list, the workers that meet it, and the gateway's own
/// selection judges a wider list there (`admitted_pool` in
/// `model_gateway/src/routers/common/placement.rs`). Every worker of the
/// three states meets the demand, so the same lists answer by the
/// question where the request states none.
///
/// The decision asks no question. The prefill's one partner is not ready
/// beside a decode over its thresholds that pairs with nobody. With no
/// demand every ready decode is over its thresholds, and the shed is
/// saturated. Behind the demand the health stage names it, which left
/// the pass nobody.
///
/// A pass the overload veto ended keeps its word. The partner is over
/// its thresholds beside a decode with room that pairs with nobody and
/// stands under a liveness doubt. With no demand the request has no
/// endpoint, under the health stage. Behind the demand the shed stays
/// saturated.
///
/// The rule is asked behind a shed with no endpoint for a request that
/// states no demand alone. The first decision sheds the request for the
/// decode side: the prefill's one partner stands under a liveness doubt.
/// The rule takes the prefill and that decode. With no demand the next
/// decision pairs the two across the doubt. Behind the demand the shed
/// answers the call with its side, and the rule is not asked.
///
/// A shed with no endpoint that stands behind the rule names no side. Of
/// two prefills one is over its thresholds and one under a liveness doubt,
/// the decode is not ready, and the rule takes no prefill.
///
/// The call acts on no word of a list for a request that states a
/// demand: the decision's own, or one the call before left on its
/// thread. That call shed over its prefills, and its shed stood. The
/// request that states the demand is shed as saturated by its first
/// decision, and its rule takes no prefill: it is shed under the rule's
/// name. The framework's own case of a part holds the word such a
/// decision says.
#[test]
fn a_request_that_states_a_hard_demand_is_answered_as_before_the_question() {
    let engine = in_no_order(true);
    let wire = Demands {
        runtime: 2,
        ..Demands::default()
    };
    let answered = |prefills: &str, decodes: &str, ruled: bool, demands: Demands| {
        demanding(engine, prefills, decodes, ruled, demands)
    };
    let shed = |prefills: &str, decodes: &str, ruled: bool, demands: Demands| -> Answer {
        match answered(prefills, decodes, ruled, demands).0 {
            Err(Unplaced::Shed {
                reason, emptied_by, ..
            }) => (reason, emptied_by),
            other => panic!("a shed, and not {other:?}"),
        }
    };
    let none = Demands::default();
    // No question: the count makes no shed saturated behind the demand.
    assert_eq!(shed("o+", "u+ v+x", false, none), SATURATED);
    assert_eq!(shed("o+", "u+ v+x", false, wire), HEALTHY);
    // The pass's word: the overload veto ended it, and it stays saturated.
    assert_eq!(shed("o+", "v+ s+x", false, none), HEALTHY);
    assert_eq!(shed("o+", "v+ s+x", false, wire), SATURATED);
    // The call's arm: the rule is asked behind a shed with no endpoint
    // for a request that states no demand alone.
    let (placed, asked) = answered("o+", "o-x s+", true, none);
    assert_eq!(placed.ok(), Some((0, 1)), "the rule's pair across a doubt");
    assert!(asked > 0, "the rule is asked");
    let (placed, asked) = answered("o+", "o-x s+", true, wire);
    assert!(
        matches!(
            placed,
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                emptied_by: "healthy",
                side: Some(PairSide::Decode),
                ..
            })
        ),
        "{placed:?}"
    );
    assert_eq!(asked, 0, "the rule is not asked behind the demand");
    // Behind the rule that shed names no side. The rule takes no prefill
    // here, and it narrowed the lists the first decision judged.
    let (placed, asked) = answered("v- s-", "u+", true, none);
    assert!(
        matches!(
            placed,
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                emptied_by: "healthy",
                side: None,
                ..
            })
        ),
        "{placed:?}"
    );
    assert!(asked > 0, "the rule is asked");
    // The call acts on no word behind a demand. A first call sheds over
    // its prefills, and that shed stands behind a rule that takes no
    // prefill. The next call on this thread states the demand: its
    // decision sheds as saturated, and its rule takes no prefill. It is
    // shed under the rule's name, whichever word stands.
    assert_eq!(shed("v- v-", "o+", true, none), SATURATED);
    assert_eq!(shed("v-", "o+", true, wire), ADMITS);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Under a picker that takes turns a request that states a hard demand
/// is held ahead as any other: its first decision is handed the rule's
/// places and judges the demand among them. The lists are those of the
/// call's arm above, and every worker meets the demand. The rule takes
/// the prefill and its partner under the doubt, and refuses the idle
/// decode that pairs with nobody. Among the rule's workers the pair's
/// default crosses the doubt, and the request is placed on the two: the
/// rule was asked of the three workers, then of the pick's two. Under a
/// document that keeps no order the first decision's shed answers such a
/// request, and its rule is not asked
/// ([`a_request_that_states_a_hard_demand_is_answered_as_before_the_question`]).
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
}

/// A request whose host holds it to places of the prefills or of the
/// decodes keeps the rule's name where its rule takes no worker of a
/// list, as one that states a hard demand does: the places hand the
/// decision a part of that list, the workers at them, and the call acts
/// on no word of the prefills or the decodes for such a request. Two
/// states, each answered as before a shed stood behind a rule.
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
