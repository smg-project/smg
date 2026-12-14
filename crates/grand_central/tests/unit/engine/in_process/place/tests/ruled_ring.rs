//! The cases of a hash ring with a bounded-load rule under a route's rule:
//! which workers its bound counts, and which the rule is asked of.

use super::*;

/// One state of
/// [`a_bounded_ring_reads_its_bound_over_the_workers_a_routes_rule_takes`]:
/// the requests its three workers hold, in the ring's order from the
/// request's place, the one of them the route's rule refuses, and the one
/// the request goes to.
type Ruled = ([usize; 3], Option<usize>, usize);

/// Under a bounded-load rule a request that states a route's rule is
/// placed as the gateway's own policy places it. That policy is handed
/// the workers the rule takes and no other
/// (`model_gateway/src/routers/common/placement.rs`, lines 1691 to 1696 at
/// fe495ce55). So its mean, its bound and its place's owner are those
/// workers' (`model_gateway/src/policies/prefix_hash.rs`, lines 262 to 273
/// and 289 to 301). Three workers stand on the lent ring, and the rule
/// refuses one of them. Under the preset's rule a worker is past the
/// bound where it holds more requests than the mean and ten more, the
/// request counted in the mean.
///
/// In the first state the rule refuses the place's owner, which is idle.
/// The next worker on the ring holds 30 requests and the third none. The
/// bound over the rule's two is 25.5: the next worker is passed over, and
/// the third takes the request. Over all three the bound is 20.3, and the
/// idle owner keeps the key with the next worker behind it.
///
/// In the second the rule refuses the third worker, which holds 60
/// requests. The owner holds 24 and the next worker none. The bound over
/// the rule's two is 22.5: the owner is passed over, and the next worker
/// takes the request. Over all three the bound is 38.3.
///
/// In the third the rule refuses the third worker, which is idle. The
/// owner holds 40 requests and the next worker 38. The bound over the
/// rule's two is 49.5, and the owner takes the request. Over all three
/// the bound is 36.3.
///
/// The last is the first with no rule: the request goes to the owner.
///
/// Each state that states a rule is asked a second time, over a list of
/// the rule's two workers with no rule stated. The request goes to the
/// same worker there: what a state expects is the ring's own answer over
/// that list.
///
/// Each state is asked under six keys, whose places start the walk at
/// more than one worker. A failure names each ask that parts, with the
/// worker its request went to.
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
    // Where a request of `key` goes in a state, as the steps of the ring's
    // walk from the request's place to its worker, and the place's owner
    // by its place in the list. `alone` lists the rule's workers and states
    // no rule. Each ask is made over workers of its own.
    let asked = |key: &str, (held, refused, _): Ruled, alone: bool| {
        let list = pool(3);
        let ring = Lent(order.iter().map(|&at| list[at].url().to_owned()).collect());
        let place = ring.head_position(Head::Text(key));
        let from = (place.expect("a lender of heads") % 3) as usize;
        // The worker the ring's walk reaches `steps` behind the place.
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

/// Under a ring with a bounded-load rule a single request's rule is asked
/// of every worker of its list ahead of the decision, in the list's order,
/// and of the decision's pick behind that. The ring with no such rule
/// holds no request: the rule is asked of its pick alone.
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

/// Under a ring with a bounded-load rule a rule that takes no worker sheds
/// the request under its name with no decision made: it is asked of each
/// worker of the list once, and of no pick.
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
