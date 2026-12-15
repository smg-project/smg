//! Round robin rotates a narrowed set separately, even if the refused worker is
//! unready. In classic selection a narrowed list loses its name and takes no turn
//! of the whole list.

use super::*;

/// A fresh classic policy starts its first set at the first worker. A fresh engine
/// chooses its own start, which for these pairs matches classic's second turn.
#[test]
fn a_ruled_requests_turn_goes_among_the_workers_its_rule_takes() {
    for (road, fresh) in turning() {
        for refused in 0..3 {
            let list = pool(3);
            let members = PublishedList::new(Arc::clone(&list));
            let engine = fresh();
            let placed = || placed_under(engine, &list, &members, Some(refused));
            let six: Vec<usize> = (0..6).map(|_| placed()).collect();
            let taken: Vec<usize> = (0..3).filter(|&at| at != refused).collect();
            let (first, second) = (taken[0], taken[1]);
            let classic = [first, second, first, second, first, second, first];
            assert_eq!(six, classic[1..], "{road}, {refused} refused");
            let mut shares = [0; 3];
            for _ in 0..600 {
                shares[placed()] += 1;
            }
            let mut even = [300; 3];
            even[refused] = 0;
            assert_eq!(shares, even, "{road}, {refused} refused");
        }
    }
}

#[test]
fn a_ruled_request_takes_no_turn_of_the_whole_list() {
    for (road, fresh) in turning() {
        for refused in 0..3 {
            let list = pool(3);
            let members = PublishedList::new(Arc::clone(&list));
            let engine = fresh();
            let placed = |refused| placed_under(engine, &list, &members, refused);
            let (mut plain, mut ruled) = ([0; 3], [0; 3]);
            for _ in 0..600 {
                plain[placed(None)] += 1;
                plain[placed(None)] += 1;
                ruled[placed(Some(refused))] += 1;
            }
            let no_rule = "the requests with no rule";
            assert_eq!(plain, [400; 3], "{road}, {refused} refused: {no_rule}");
            let mut even = [300; 3];
            even[refused] = 0;
            assert_eq!(ruled, even, "{road}, {refused} refused: the ruled ones");
        }
    }
}

/// A hard demand forces a whole decision here. As in classic selection, only workers
/// on the requested wire that pass the rule share the rotation.
#[test]
fn a_request_held_to_a_wire_turns_among_the_workers_its_rule_takes() {
    // The last pool has five consecutive refusals, more than one decision can name.
    let pools: [(usize, &[usize], Option<usize>); 3] = [
        (5, &[0, 3, 4], Some(4)),
        (6, &[0, 4, 5], None),
        (7, &[0, 6], None),
    ];
    for (workers, takes, other) in pools {
        let engine = hosted(preset("round_robin"));
        let list = pool(workers);
        let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
            let at = list.iter().position(|held| Arc::ptr_eq(held, worker));
            let mut facts = FixedFacts::default();
            facts.demands.runtime = if at == other { 2 } else { 1 };
            facts
        });
        let taken: Vec<WorkerId> = takes
            .iter()
            .map(|&at| worker_id(list[at].as_ref()))
            .collect();
        let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
        let request = PlaceRequest {
            admits: Some(&admits),
            demands: Demands {
                runtime: 1,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let on_wire: Vec<usize> = takes
            .iter()
            .copied()
            .filter(|&at| Some(at) != other)
            .collect();
        let mut shares = vec![0; workers];
        for _ in 0..40 * on_wire.len() {
            let placement = engine.place(&request).expect("a placement");
            let at = list
                .iter()
                .position(|worker| Arc::ptr_eq(worker, &placement.worker));
            shares[at.expect("a worker of the list")] += 1;
        }
        let mut even = vec![0; workers];
        for &at in &on_wire {
            even[at] = 40;
        }
        assert_eq!(shares, even, "{workers} workers, the rule takes {takes:?}");
    }
}

#[test]
fn a_rule_that_refuses_a_worker_not_ready_takes_no_turn_of_the_list() {
    for (road, fresh) in turning() {
        let list = pool(3);
        list[0].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let six: Vec<usize> = (0..6)
            .map(|_| placed_under(engine, &list, &members, Some(0)))
            .collect();
        assert_eq!(six, [2, 1, 2, 1, 2, 1], "{road}");
        assert_eq!(word.load(atomic::Ordering::Relaxed), before, "{road}");
    }
}

/// Before picking, check the list once in order and keep accepted places on both
/// sides of the first refusal.
#[test]
fn the_hold_ahead_asks_the_list_once_and_keeps_each_place_the_rule_takes() {
    for (road, fresh) in turning() {
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let id = |at: usize| worker_id(list[at].as_ref());
        let asked = RefCell::new(Vec::new());
        let admits = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            worker_id(worker) != id(1) && worker_id(worker) != id(2)
        };
        let six: Vec<usize> = (0..6)
            .map(|_| placed_by(engine, &list, &members, Some(&admits)))
            .collect();
        assert_eq!(six, [3, 0, 3, 0, 3, 0], "{road}");
        let calls = six.iter().flat_map(|&pick| (0..4).chain([pick]));
        let calls: Vec<WorkerId> = calls.map(id).collect();
        assert_eq!(*asked.borrow(), calls, "{road}: the list, then the pick");
    }
}

/// An unruled turn that lands on the unready worker falls back to the same set
/// as a rule that refuses it. Both must follow the same sequence as classic.
#[test]
fn a_ruled_request_and_a_refused_turn_turn_one_rotation_of_their_workers() {
    let classic = [0, 2, 0, 2, 0];
    for (road, fresh) in turning() {
        let list = pool(3);
        list[1].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let placed = |ruled: bool| placed_under(engine, &list, &members, ruled.then_some(1));
        let read = [false, true, false, true, true].map(placed);
        assert_eq!(read, classic, "{road}");
    }
}

/// The preset's pass and a whole retry must key the set by worker ID and DP rank
/// in list order. Here the shared sequence starts on classic's second turn.
#[test]
fn a_ruled_first_attempt_and_a_ruled_retry_turn_one_rotation_of_their_workers() {
    let five = [2, 0, 2, 0, 2];
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let second = worker_id(list[1].as_ref());
        let admits = |worker: &dyn Worker| worker_id(worker) != second;
        let tried = [second];
        let placed = |retry: bool| {
            let request = PlaceRequest {
                attempt: u8::from(retry),
                tried: if retry { &tried[..] } else { &[] },
                admits: Some(&admits),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let placement = engine.place(&request).expect("a placement");
            let at = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            list.iter().position(at).expect("a worker of the list")
        };
        let read = [false, true, false, true, true].map(placed);
        assert_eq!(read, five, "{road}");
    }
}

/// Here only a whole decision returns the request ID as the routing key, with
/// or without a rule (see `turning` for the effect of each scorer).
#[test]
fn a_request_held_to_its_rules_workers_is_one_pick_where_its_place_is() {
    fn keyed_by_id(scorer: Option<&str>) -> &'static InProcess {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        let rid = KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        };
        document.view.routing_key = Some(RoutingKeySpec {
            sources: vec![rid],
            strip_lineage: false,
        });
        if let Some(scorer) = scorer {
            let profile = document.profiles.get_mut("round_robin");
            let scorer = serde_json::from_str(scorer).expect("a scorer");
            profile.expect("the preset's profile").score.push(scorer);
        }
        hosted(engine_of(&document))
    }
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let roads = [
        (None, false),
        (Some(r#""least-load""#), true),
        (Some(cost), false),
    ];
    for (scorer, scored) in roads {
        let engine = keyed_by_id(scorer);
        let said = scorer.unwrap_or("no scorer");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let second = worker_id(list[1].as_ref());
        let admits = |worker: &dyn Worker| worker_id(worker) != second;
        let named = |admits: Option<WorkerRule<'_>>| {
            let request = PlaceRequest {
                request_id: Some("request-1"),
                admits,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let placement = engine.place(&request).expect("a placement");
            let refused = admits.is_some() && placement.id() == second;
            assert!(!refused, "{said}: the rule refuses the second");
            placement.routing_key.map(str::to_owned)
        };
        let id = scored.then(|| "request-1".to_owned());
        for _ in 0..4 {
            assert_eq!(named(None), id, "no rule, {said}");
            assert_eq!(named(Some(&admits)), id, "a rule, {said}");
        }
    }
}

/// Start the budget before the hold. Expiry there must advance neither rotation.
#[test]
fn the_hold_ahead_spends_the_requests_budget() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let first = worker_id(list[0].as_ref());
        let slow = |worker: &dyn Worker| {
            thread::sleep(Duration::from_millis(2));
            worker_id(worker) != first
        };
        let request = PlaceRequest {
            budget_micros: 1_000,
            admits: Some(&slow),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let shed = Unplaced::Shed {
            reason: ShedReason::Deadline,
            emptied_by: "budget",
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(engine.place(&request).err(), Some(shed), "{road}");
        let after = word.load(atomic::Ordering::Relaxed);
        assert_eq!(after, before, "{road}: no turn of the list");
        // The maximum budget exceeds 70 minutes, well beyond this run.
        let roomy = PlaceRequest {
            budget_micros: u32::MAX,
            ..request
        };
        let turns = [(); 2].map(|()| {
            let placement = engine.place(&roomy).expect("a placement");
            let placed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            list.iter().position(placed)
        });
        assert_eq!(turns, [Some(2), Some(1)], "{road}: the first turns");
    }
}
