//! For single requests, match the gateway's bounded ring. The route rule limits both
//! key ownership and the workers in the mean, which includes the incoming request.
//! For these loads the preset's bound is the mean plus ten requests.

use super::*;

/// Requests in flight, excluded worker and expected pick, all in ring order
/// starting at the key's original owner.
type Ruled = ([usize; 3], Option<usize>, usize);

/// Excluding the idle owner leaves the next worker over the bound. The third gets the key.
#[test]
fn a_bounded_ring_reads_its_bound_over_the_workers_a_routes_rule_takes() {
    const STATES: [Ruled; 4] = [
        ([0, 30, 0], Some(0), 2),
        ([24, 0, 60], Some(2), 1),
        ([40, 38, 0], Some(2), 0),
        ([0, 30, 0], None, 0),
    ];
    let engine = hosted(preset("prefix_hash"));
    let order = [2, 0, 1];
    // Return the pick's distance around the ring and the original owner's list index.
    // `alone` applies the route rule to the list before placement, as the gateway does.
    let asked = |key: &str, (held, refused, _): Ruled, alone: bool| {
        let list = pool(3);
        let ring = Lent(order.iter().map(|&at| list[at].url().to_owned()).collect());
        let place = ring.head_position(Head::Text(key));
        let from = (place.expect("a lender of heads") % 3) as usize;
        let along = |steps: usize| order[(from + steps) % 3];
        for (steps, requests) in held.into_iter().enumerate() {
            (0..requests).for_each(|_| list[along(steps)].increment_load());
        }
        let refused = refused.map(|steps| worker_id(list[along(steps)].as_ref()));
        let admits = |worker: &dyn Worker| refused != Some(worker_id(worker));
        let listed: Arc<[Arc<dyn Worker>]> = if alone {
            let taken = list.iter().filter(|worker| admits(worker.as_ref()));
            taken.cloned().collect()
        } else {
            Arc::clone(&list)
        };
        let members = PublishedList::new(listed);
        let rule: Option<WorkerRule<'_>> = (refused.is_some() && !alone).then_some(&admits);
        let headers = [("x-smg-routing-key", key)];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            admits: rule,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        let reached = |steps: &usize| Arc::ptr_eq(&placement.worker, &list[along(*steps)]);
        ((0..3).find(reached), along(0))
    };
    let mut parted = Vec::new();
    let mut owners = BTreeSet::new();
    for key in ["conv-1", "conv-2", "conv-3", "conv-4", "conv-5", "conv-6"] {
        for (at, state) in STATES.into_iter().enumerate() {
            let takes = Some(state.2);
            let (went, owner) = asked(key, state, false);
            owners.insert(owner);
            if went != takes {
                parted.push(format!("{key}, state {at}: went to {went:?}"));
            }
            if state.1.is_some() {
                let (went, _) = asked(key, state, true);
                if went != takes {
                    parted.push(format!(
                        "{key}, state {at}, the rule's workers alone: {went:?}"
                    ));
                }
            }
        }
    }
    assert!(parted.is_empty(), "{parted:#?}");
    assert!(owners.len() > 1, "every place has one owner");
}

/// The bounded ring checks the list in order, then its pick. The plain ring checks just its pick.
#[test]
fn a_bounded_ring_asks_a_routes_rule_of_its_whole_list_ahead() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let listed: Vec<WorkerId> = list.iter().map(|one| worker_id(one.as_ref())).collect();
    let asked = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let bounded = hosted(preset("prefix_hash"));
    let placed = bounded.place(&request).expect("a placement").id();
    let with_pick = [&listed[..], &[placed]].concat();
    assert_eq!(*asked.borrow(), with_pick, "the list, then the pick");

    asked.borrow_mut().clear();
    let plain = hosted(preset("consistent_hashing"));
    let placed = plain.place(&request).expect("a placement").id();
    assert_eq!(*asked.borrow(), [placed], "the pick alone");
}

#[test]
fn a_bounded_rings_rule_that_takes_no_worker_sheds_ahead_of_a_decision() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let listed: Vec<WorkerId> = list.iter().map(|one| worker_id(one.as_ref())).collect();
    let asked = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        false
    };
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let engine = hosted(preset("prefix_hash"));
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert_eq!(*asked.borrow(), listed, "the list, and no decision");
}
