//! On these nonempty lists, a rule accepting nobody sheds under `admits` unless
//! no worker meets the hard demand or reading the records faults.
//! Turn-taking pickers check the list before deciding. Under `InOrder` the rule
//! sees ready targets first, then the list once if none can take the request.
//! The list check includes unready workers so a rule accepting only those leaves
//! the refusal to the decision's health filter.

use super::*;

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

/// A host rule can reject everyone on demand alone. Classic selection checks the wire
/// first, so the decision must report `wires` when no worker matches that runtime.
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

#[test]
fn a_rule_that_takes_no_worker_sheds_where_a_worker_meets_the_demands() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
            let mut facts = FixedFacts::default();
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

/// One fact for two workers faults on the first record read. With a demand, the engine
/// must catch that fault. Without one, this refusal must leave the records unread.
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
                summary: None,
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

/// Classic gRPC has its own refusal when no worker supports the images, regardless of health.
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
