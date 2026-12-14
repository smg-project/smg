//! A rule that takes no worker of its list: its request is shed under the
//! rule's name, ahead of a decision under a picker that takes turns and
//! behind one decision under a picker that takes none, a demand no worker
//! meets is the decision's to refuse, the list's records are read for a
//! demand alone, and a rule whose workers are not ready is the decision's
//! to answer.

use super::*;

/// Under a picker that takes turns, a request whose route's rule takes no
/// worker of its list is shed ahead of a decision: with no endpoint, under
/// the rule's name. The rule is asked of each worker of the list once, in
/// the list's order, and of no pick, and no turn of the list is taken.
#[test]
fn a_rule_that_takes_no_worker_sheds_ahead_of_a_decision_under_turns() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let asked = RefCell::new(Vec::new());
        let nobody = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            false
        };
        let request = PlaceRequest {
            admits: Some(&nobody),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let shed = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(engine.place(&request).err(), Some(shed), "{road}");
        let calls: Vec<WorkerId> = (0..3).map(|at| worker_id(list[at].as_ref())).collect();
        assert_eq!(*asked.borrow(), calls, "{road}: the list once, and no pick");
        let after = word.load(atomic::Ordering::Relaxed);
        assert_eq!(after, before, "{road}: no turn of the list");
    }
}

/// A request whose hard demands no worker of its list meets is its
/// decision's to refuse, where its rule takes no worker either. A host's
/// rule is its whole test of a worker, so it refuses every worker for
/// such a request, and the cause is the demand. Under a picker that
/// takes turns the rule is asked of the list once, ahead of that
/// decision, and of no pick. The answer is the one the same request is
/// given with no rule: with no endpoint, under the stage of the runtime
/// it states. No turn of the list is taken.
///
/// The gateway's classic selection narrows a request's workers to its
/// wire ahead of its route's rule, and words the refusal of a wire that
/// leaves nobody. A recorded row of the media sheet holds a hinted retry
/// whose pin leaves its wire nobody
/// (`tests/classic/sheets/media_refs.json`).
#[test]
fn a_demand_no_worker_meets_is_refused_by_the_decision_where_the_rule_takes_none() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::with_facts(Arc::clone(&list), |_| {
            let mut facts = FixedFacts::default();
            facts.demands.runtime = 1;
            facts
        });
        let engine = fresh();
        let asked = RefCell::new(Vec::new());
        let nobody = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            false
        };
        // No worker is of the second runtime.
        let plain = PlaceRequest {
            demands: Demands {
                runtime: 2,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let ruled = PlaceRequest {
            admits: Some(&nobody),
            made: Default::default(),
            ..plain
        };
        let refused = || Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "wires",
            retry_after_secs: 1,
            side: None,
        };
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let answer = engine.place(&ruled).err();
        assert_eq!(answer, Some(refused()), "{road}: the decision's own word");
        let calls: Vec<WorkerId> = (0..3).map(|at| worker_id(list[at].as_ref())).collect();
        assert_eq!(*asked.borrow(), calls, "{road}: the list once, and no pick");
        let answer = engine.place(&plain).err();
        assert_eq!(answer, Some(refused()), "{road}: as with no rule");
        let after = word.load(atomic::Ordering::Relaxed);
        assert_eq!(after, before, "{road}: no turn of the list");
    }
}

/// Where a worker of the list meets the request's hard demands and its
/// rule takes no worker, the cause is the rule: under a picker that takes
/// turns the request is shed ahead of a decision, with no endpoint, under
/// the rule's name. The rule is asked of the list once and of no pick,
/// and no turn of the list is taken.
#[test]
fn a_rule_that_takes_no_worker_sheds_where_a_worker_meets_the_demands() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
            let mut facts = FixedFacts::default();
            // The last worker alone is of the request's runtime.
            let last = Arc::ptr_eq(worker, &list[2]);
            facts.demands.runtime = if last { 2 } else { 1 };
            facts
        });
        let engine = fresh();
        let asked = RefCell::new(Vec::new());
        let nobody = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            false
        };
        let request = PlaceRequest {
            admits: Some(&nobody),
            demands: Demands {
                runtime: 2,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let shed = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(engine.place(&request).err(), Some(shed), "{road}");
        let calls: Vec<WorkerId> = (0..3).map(|at| worker_id(list[at].as_ref())).collect();
        assert_eq!(*asked.borrow(), calls, "{road}: the list once, no decision");
        let after = word.load(atomic::Ordering::Relaxed);
        assert_eq!(after, before, "{road}: no turn of the list");
    }
}

/// A rule that takes no worker reads the records of its list for a demand
/// alone, and under the engine's catch. Two workers lent with one fact, a
/// fault of the host's that the first read of the list's records refuses.
/// Under a picker that takes turns, a request that states no demand and
/// whose rule takes neither worker is shed under the rule's name: no
/// record is read for it, and no fault is counted. The same request with
/// a demand is answered a fault, counted once, and nothing unwinds into
/// its caller. The rule is asked of both workers each time.
#[test]
fn a_rule_that_takes_no_worker_reads_its_lists_records_for_a_demand_alone() {
    use crate::engine::in_process::lists::ListCell;

    for (road, fresh) in turning() {
        for runtime in [0, 1] {
            let list = pool(2);
            let cell = ListCell::default();
            let short = [FixedFacts::default()];
            let lent = LentList {
                workers: &list,
                cell: &cell,
                facts: Some(&short),
            };
            let engine = fresh();
            let asked = Cell::new(0);
            let nobody = |_: &dyn Worker| {
                asked.set(asked.get() + 1);
                false
            };
            let request = PlaceRequest {
                admits: Some(&nobody),
                demands: Demands {
                    runtime,
                    ..Demands::default()
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
            };
            let before = engine.faults();
            let answer = engine.place(&request).err();
            let faults = engine.faults() - before;
            let (expected, counted) = if runtime == 0 {
                let shed = Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    emptied_by: "admits",
                    retry_after_secs: 1,
                    side: None,
                };
                (shed, 0)
            } else {
                (Unplaced::Refused(DecisionRefused::Faulted), 1)
            };
            assert_eq!(answer, Some(expected), "{road}, a demand of {runtime}");
            assert_eq!(faults, counted, "{road}, a demand of {runtime}");
            assert_eq!(asked.get(), 2, "{road}: the list once, and no pick");
        }
    }
}

/// A request whose route's rule takes no worker of its list is shed with no
/// endpoint under the rule's name, behind one decision: the rule is asked
/// of that decision's picks, then once of every worker of the list, ready
/// or not, and no second decision is made.
///
/// The classic gRPC route answers a refusal of its own where no worker can
/// take a request's images, by what the workers can do and not by their
/// health
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs:1465-1472`).
#[test]
fn a_rule_that_takes_no_worker_is_shed_under_its_name() {
    let (engine, heard) = in_order(false);
    let list = pool(6);
    list[5].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        false
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let calls: Vec<_> = (0..4).chain(0..6).map(id).collect();
    assert_eq!(*asked.borrow(), calls);
    assert_eq!(heard.lock().as_slice(), given_up(id(0)), "one decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A rule that takes no worker sheds the request so where no pick of the
/// first decision is ready too. No pick is asked of the rule: it is asked
/// once of every worker of the list, and no second decision is made.
#[test]
fn a_rule_that_takes_no_worker_is_shed_where_no_pick_is_ready() {
    let (engine, heard) = in_order(false);
    let list = pool(6);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        false
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let calls: Vec<_> = (0..6).map(id).collect();
    assert_eq!(*asked.borrow(), calls, "no pick, and the list once");
    assert_eq!(heard.lock().as_slice(), given_up(id(0)), "one decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A rule that takes workers none of which is ready is the decision's to
/// answer: held to them, it sheds by its own filter and names it. The rule
/// is asked of a worker that is not ready too, which tells this request
/// from one whose rule takes no worker.
#[test]
fn a_rule_whose_workers_are_not_ready_is_answered_by_the_decision() {
    let engine = hosted(preset("round_robin"));
    let list = pool(4);
    list[3].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let last = worker_id(list[3].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == last;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&request).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "healthy"));
}
