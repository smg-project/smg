//! A call's later decisions, held to the workers its route's rule takes:
//! the rule's one worker in a long list, placed though tried or
//! overloaded, the places kept in ascending order, a key whose owner the
//! rule refuses and a fresh key's pin, what the call has left of the
//! budget, a rule that changes its answer or panics at the list, first
//! picks that are not ready, and what an ask is made of.

use super::*;

/// The one worker of a long list the route's rule takes is found by the
/// call's second decision: the first names four others, the rule refuses
/// them, the rule is asked of the sixteen workers of the list, and the
/// second decision is held to the worker it takes.
///
/// The classic router places such a request too: it narrows the list by
/// the rule ahead of its policy
/// (`model_gateway/src/routers/common/placement.rs:504-509`).
#[test]
fn the_one_worker_a_rule_takes_in_a_long_list_is_found_by_the_second_decision() {
    let (engine, heard) = in_order(false);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let far = id(14);
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[14]));
    assert_eq!(calls.get(), 4 + 16 + 1, "four picks, the list, the pick");
    let mut said = given_up(id(0)).to_vec();
    said.push(("issued at 0".to_owned(), far));
    assert_eq!(heard.lock().as_slice(), said);
}

/// The call's later decisions are made among the workers the rule takes,
/// so the rule's one worker is placed where a decision over the whole list
/// never names it. A retry that tried it is handed it again: the filter of
/// tried workers is soft. Over its overload thresholds, it is answered by
/// the binding's rule for a list wholly over them: taken where the binding
/// falls back, shed as saturated where the binding sheds.
///
/// The classic router answers the same three ways: it narrows by the rule
/// first (`model_gateway/src/routers/common/placement.rs:504-509`), steps
/// the tried workers aside while another is left (`:556-576`), and falls
/// back over a pool that is all overloaded (`:577-579`).
#[test]
fn the_rules_only_worker_is_placed_though_tried_or_overloaded() {
    let engine = hosted(preset("passthrough"));
    let list = pool(5);
    let members = PublishedList::new(Arc::clone(&list));
    let only = worker_id(list[4].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == only;
    let tried = [only];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&retry).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[4]), "tried, and alone");
    drop(placement);

    list[4].set_overloaded(true);
    let first = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&first).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[4]), "the fallback");
    drop(placement);

    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let members = PublishedList::new(Arc::clone(&list));
    let first = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let Some(Unplaced::Shed { reason, .. }) = shedding.place(&first).err() else {
        panic!("a shed");
    };
    assert_eq!(reason, ShedReason::Saturated);
}

/// The places a call keeps are the list's places whose worker the rule
/// takes, ascending, each once, ready or not. Under a profile that draws,
/// sixty-four requests all land on workers the rule takes, and on more
/// than one of them.
#[test]
fn the_places_a_rule_takes_are_ascending_and_hold_every_later_pick() {
    let engine = hosted(preset("random"));
    let list = pool(64);
    list[3].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let thirds = || (0..64).step_by(3);
    let taken: BTreeSet<WorkerId> = thirds().map(|at| worker_id(list[at].as_ref())).collect();
    let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut call = Call::default();
    call.missed.push(worker_id(list[1].as_ref()));
    // A request that states no rule keeps no places.
    let unruled = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    hold_to_rule(&unruled, Some(members.lent()), None, &mut call.admitted).expect("no rule");
    assert_eq!(call.admitted.as_deref(), None);
    hold_to_rule(&request, Some(members.lent()), None, &mut call.admitted)
        .expect("the rule takes workers");
    let places: Vec<u32> = thirds().map(|at| at as u32).collect();
    assert_eq!(call.admitted.as_deref(), Some(&places[..]));

    let mut placed = BTreeSet::new();
    for turn in 0..64 {
        let placement = engine.place(&request).expect("a placement");
        assert!(taken.contains(&placement.id()), "turn {turn}");
        placed.insert(placement.id());
    }
    assert!(placed.len() > 1, "more than one of the rule's workers");
}

/// A keyed request whose owner the rule refuses is placed among the
/// workers the rule takes, and the key's next request under the same rule
/// lands on the same worker. A key that held one worker keeps it: its
/// request with no rule lands there as before. Under the sessions rule the
/// first decision names the key's pin alone, so every such request asks
/// the rule of the list: one call for the pin, sixteen for the list, one
/// for the pick. Under the hash ring the first decision names the owner
/// and three workers behind it, and the list is asked where the rule
/// refuses all four.
#[test]
fn a_keyed_request_whose_owner_the_rule_refuses_stays_on_one_worker() {
    for policy in ["manual", "consistent_hashing"] {
        let engine = hosted(preset(policy));
        let list = pool(16);
        let members = PublishedList::new(Arc::clone(&list));
        let mut by_list = 0;
        for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let keyed = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let owner = engine.place(&keyed).expect("a placement").id();
            let calls = Cell::new(0);
            let admits = |worker: &dyn Worker| {
                calls.set(calls.get() + 1);
                let id = worker_id(worker);
                id != owner && id.0 % 2 == owner.0 % 2
            };
            let ruled = PlaceRequest {
                admits: Some(&admits),
                made: Default::default(),
                ..keyed
            };
            let first = engine.place(&ruled).expect("a placement").id();
            assert!(first != owner && first.0 % 2 == owner.0 % 2, "{policy}");
            by_list += usize::from(calls.get() > 16);
            if policy == "manual" {
                assert_eq!(calls.get(), 1 + 16 + 1, "{key}");
            }
            let again = engine.place(&ruled).expect("a placement").id();
            assert_eq!(again, first, "{policy}, {key}");
            let unruled = engine.place(&keyed).expect("a placement").id();
            assert_eq!(unruled, owner, "{policy}, {key}: the key keeps its owner");
        }
        assert!(by_list > 0, "{policy}: no key asked the rule of the list");
    }
}

/// A fresh key whose first decision names workers the rule refuses keeps no
/// pin of them: the commit refused every target of that decision, and the
/// claim it made goes with it. The request is sent to the rule's one
/// worker, and that worker is the key's pin: the key's request with no rule
/// lands there.
///
/// The classic router pins no worker its rule refuses: it narrows the list
/// by the rule ahead of its policy (`Candidates::of`,
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_fresh_key_keeps_no_pin_of_a_worker_its_rule_refused() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    rule.expect("the stock rule").assignment = Assignment::MinLoad;
    let engine = hosted(engine_of(&document));
    // Four idle workers and a busier one: the first decision names the four.
    let list = pool(5);
    list[4].increment_load();
    let members = PublishedList::new(Arc::clone(&list));
    let busy = worker_id(list[4].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == busy;
    let headers = [(MANUAL_SESSION_HEADER, "talk-fresh")];
    let keyed = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let ruled = PlaceRequest {
        admits: Some(&admits),
        made: Default::default(),
        ..keyed
    };
    let mut placement = engine.place(&ruled).expect("a placement");
    placement.sent(Side::Single);
    assert_eq!(placement.id(), busy);
    let next = engine.place(&keyed).expect("a placement");
    assert_eq!(next.id(), busy, "the pin is the worker that served the key");
}

/// A call that holds nothing ahead of its first decision gives that decision
/// the request's whole budget, and a later
/// one what the call has left of it. A request none of whose budget is left
/// is shed under `budget`, with no further decision. A request that states
/// no budget is given none, and no instant is kept for it.
#[test]
fn a_later_decision_is_given_what_the_call_has_left_of_the_budget() {
    let slow = |list: &Arc<[Arc<dyn Worker>]>| {
        let far = worker_id(list[6].as_ref());
        move |worker: &dyn Worker| {
            thread::sleep(Duration::from_millis(2));
            worker_id(worker) == far
        }
    };
    let (engine, heard, budgets) = in_order_budgets(false);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let admits = slow(&list);
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[6]));
    let given = budgets.lock().clone();
    assert_eq!((given.len(), given[0]), (2, 10_000_000));
    // Less by the rule's calls at least, and not a tenth of the budget
    // gone: what is left of it, and no other number.
    let left = 9_000_000..=10_000_000 - 2_000;
    assert!(left.contains(&given[1]), "{given:?}");
    drop(placement);
    heard.lock().clear();

    let short = PlaceRequest {
        budget_micros: 1_000,
        ..request
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::Deadline,
        emptied_by: "budget",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&short).err(), Some(shed));
    let first = worker_id(list[0].as_ref());
    assert_eq!(heard.lock().as_slice(), given_up(first), "one decision");

    let unbounded = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut call = Call::default();
    assert_eq!(call.left(&unbounded), Ok(0));
    assert!(
        call.began.is_none(),
        "no clock for a request with no budget"
    );
}

/// A rule that takes a worker when it is asked of the list and refuses it
/// as a pick places no request on it: the pick's answer stands. The call
/// asks the list no second time, names the worker again while no other is
/// left, and ends with no worker.
#[test]
fn a_rule_that_changes_its_answer_places_no_request_on_a_refused_pick() {
    let (engine, heard) = in_order(false);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let calls = Cell::new(0);
    // Calls 5 to 12 are the list's walk: the sixth worker is taken there,
    // and nowhere else.
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        (5..=12).contains(&calls.get()) && worker_id(worker) == id(5)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(calls.get(), 4 + 8 + 2, "the list is asked once");
    assert_eq!(
        heard.lock().as_slice(),
        [given_up(id(0)), given_up(id(5)), given_up(id(5))].concat()
    );
}

/// A call whose first decision names workers that are not ready has its
/// route's rule asked of the list behind that decision, though the rule
/// refused nobody: a pick that is not ready is not asked of it, so such a
/// decision learns nothing of the rule. Over a list whose first twelve
/// workers are not ready, three decisions over the whole list name them
/// four by four, and the request had no worker though the thirteenth is
/// ready and the rule takes it. Held to that worker, the second decision
/// names it.
///
/// The classic router places it: it narrows the list by the rule
/// (`accepted_by`, `model_gateway/src/routers/common/placement.rs:474-483`
/// on main `77d6a42d3`) and picks among the workers that are available
/// (`:1338-1341` there).
#[test]
fn a_call_whose_first_picks_are_not_ready_is_held_to_the_rules_workers() {
    let (engine, heard) = in_order(false);
    let list = pool(13);
    for worker in &list[..12] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let far = id(12);
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[12]));
    assert_eq!(calls.get(), 13 + 1, "the list, then the pick");
    let mut said = given_up(id(0)).to_vec();
    said.push(("issued at 0".to_owned(), far));
    assert_eq!(heard.lock().as_slice(), said);
    drop(placement);
    heard.lock().clear();

    // A rule that takes that worker of the list and refuses it as a pick:
    // the list is asked once, and the third decision is the call's last.
    calls.set(0);
    let fickle = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 13 && worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&fickle),
        ..request
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(calls.get(), 13 + 2, "the list is asked once");
    let three = [0, 12, 12].map(|first| given_up(id(first)));
    assert_eq!(heard.lock().as_slice(), three.concat());
}

/// The rule is asked of the list while the call holds no decision: where it
/// panics there, the decision it refused was given up by name already, and
/// no lease is left behind.
#[test]
fn a_rule_that_panics_at_the_list_leaves_no_lease_behind() {
    let (engine, heard) = in_order(false);
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let first = worker_id(list[0].as_ref());
    let calls = Cell::new(0);
    // The four picks are refused, and the list's first worker panics.
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() <= 4, "this rule panics");
        false
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(heard.lock().as_slice(), given_up(first));
    assert_eq!(engine.unheard(), 0);
}

/// An ask is made of what its call's earlier asks handed on: the targets
/// they could not send to are left out of its decision, so it is not plain,
/// and the prompt's blocks are the ones the call's first making hashed.
#[test]
fn an_ask_is_made_of_what_its_call_handed_on() {
    let engine = preset("cache_aware");
    let tokens = (0..600).collect::<Vec<u32>>();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::None)
    };
    let mut call = Call::default();
    let document = engine.in_force();
    let blocks = {
        let first = Made::asked(engine.under(&document), &request, &call);
        assert!(first.plain().is_some());
        let facts = first.make(engine.standing_spec()).facts;
        assert!(!facts.block_hashes.is_empty());
        facts.block_hashes.as_ptr()
    };
    assert!(call.hashes.get().is_some(), "hashed in the call's cell");
    call.missed.push(WorkerId(3));
    let again = Made::asked(engine.under(&document), &request, &call);
    assert_eq!(again.plain(), None, "a missed target");
    let made = again.make(engine.standing_spec());
    assert_eq!(made.constraints.excluded, [WorkerId(3)]);
    assert!(
        ptr::eq(made.facts.block_hashes.as_ptr(), blocks),
        "hashed once a call"
    );
}
