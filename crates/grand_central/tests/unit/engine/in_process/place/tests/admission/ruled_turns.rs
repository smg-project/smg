//! A ruled request's turn under a picker that takes turns: it goes among
//! the workers its rule takes and takes no turn of the whole list, held to
//! a wire too and past a refused worker that is not ready, the hold ahead
//! asks the list once and spends the request's budget, one set of workers
//! turns one rotation, and a held request is one pick where a plain
//! request of its place is one.

use super::*;

/// Under a picker that takes turns, a request that states a route's rule
/// takes its turn among the workers the rule takes, by their own rotation,
/// on each of round robin's roads. Over three workers, whichever of them
/// the rule refuses, six such requests in a row go to the two others turn
/// about, and 600 more go 300 and 300.
///
/// The gateway's classic selection answers so: it narrows the candidates
/// by the rule ahead of its policy, and round robin turns the narrowed
/// set's own rotation (`select_single` in
/// `model_gateway/src/routers/common/placement.rs`,
/// `model_gateway/src/policies/round_robin.rs`). Run over three workers
/// with the first refused, six such requests went to the second and the
/// third turn about, and 600 went 300 and 300.
///
/// The sequence is fixed here, and is not read off the engine's first
/// answers. A fresh classic policy starts the first set it sees at that
/// set's first worker: of the two workers its rule takes, six requests
/// read the first, the second, and so on. A fresh engine starts a set at
/// a place of its own (the design's decision 14), and reads the same
/// rotation from classic's second turn on.
#[test]
fn a_ruled_requests_turn_goes_among_the_workers_its_rule_takes() {
    for (road, fresh) in turning() {
        for refused in 0..3 {
            let list = pool(3);
            let members = PublishedList::new(Arc::clone(&list));
            let engine = fresh();
            let placed = || placed_under(engine, &list, &members, Some(refused));
            let six: Vec<usize> = (0..6).map(|_| placed()).collect();
            // The two workers the rule takes, in the list's order.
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

/// A request that states a route's rule takes no turn of the whole list
/// where its rule refuses a worker: the requests with no rule keep the
/// list's turns to themselves. Over three workers, whichever of them the
/// rule refuses, 600 times two requests with no rule and one ruled
/// request: the first go 400, 400 and 400, and the ruled ones 300 and 300.
///
/// Run so through the gateway's classic selection with the first worker
/// refused, the requests with no rule went 400, 400 and 400, and the
/// ruled ones 300 and 300: a list its rule narrowed has no name there,
/// and round robin steps no list for it.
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

/// A request held to a wire turns among the workers its rule takes too.
/// Its hard demand makes it a whole decision's request under the preset.
/// Three pools, each of one runtime but for a last worker of another in
/// the first: a rule that takes the first and the fourth of five and that
/// worker of another runtime, the first and the last two of six, and the
/// first and the last of seven. The requests go to the rule's workers on
/// their wire in even shares, where a worker took the turns of the
/// refused workers ahead of it. The worker of another runtime takes
/// none: the rule takes it, and the wire does not. Five refused workers
/// in a row are more than the targets one decision names.
///
/// The gateway's classic selection narrows a pinned request's workers to
/// its wire and by its rule ahead of its policy, and round robin turns
/// the rotation of the set that is left (`select_pass` in
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_request_held_to_a_wire_turns_among_the_workers_its_rule_takes() {
    // A pool's workers, the places its rule takes, and the place of a
    // worker of another runtime than the request states, where it has one.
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
        // The rule's workers on the request's wire.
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

/// A rule narrows its request's list by the worker it refuses, ready or
/// not. Over three workers, the first not ready and refused by the rule,
/// six such requests go to the two others turn about, and the list's
/// counter stands where it stood: no turn of the list is taken.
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

/// The hold of a picker that takes turns asks the rule of each worker of
/// the list once, in the list's order, ahead of the decision, and keeps
/// every place the rule takes: those ahead of the first worker it refuses
/// and those behind it. Over four workers with the second and the third
/// refused, every request goes to the first or the fourth, turn about,
/// and pays five calls of its rule: the list's four, then the pick.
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

/// One set of workers turns one rotation where a request with no rule and
/// a ruled one reach it. Three workers, the second not ready, and a rule
/// that refuses the second. A request with no rule whose turn lands on
/// the second goes to the rotation of the two others, and a ruled request
/// goes to the rotation of the same two. Under the preset both go by the
/// short path's pass, which names a set by its workers; under a profile
/// that scores a whole decision decides both, and names it by its rows. A
/// request with no rule, a ruled one, one with no rule and two ruled ones
/// read the first, the third, the first, the third, the first, on each of
/// round robin's roads.
///
/// The gateway's classic selection turns one rotation for both, and
/// reads the same five (`model_gateway/src/policies/round_robin.rs`).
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

/// One set of workers turns one rotation on both of its roads. Three
/// workers, and a rule that refuses the second. Under the preset, a ruled
/// request's first attempt is one pick among the two others, by the short
/// path's pass. A ruled retry that tried the second is decided whole
/// among the same two. The pass names their set as the whole decision
/// names the rows it kept, by each one's id and DP rank, so the two turn
/// one rotation. A first attempt, a retry, a first attempt and two
/// retries read the third, the first, the third, the first, the third,
/// on each of round robin's roads.
///
/// The gateway's classic selection turns one rotation for both too
/// (`model_gateway/src/policies/round_robin.rs`): from its second turn on
/// it reads the same five.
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

/// A ruled request that was held to the workers its rule takes is one
/// pick among them where a plain request of its place is one pick: no
/// request is made for it, so its placement names no routing value, as a
/// plain request's names none. Under the preset with a routing key by
/// the request's own id on its binding, a request with no rule and one
/// whose rule refuses the second of four workers are each placed with no
/// value named. With a scorer behind the picker a whole decision decides
/// both, and each placement names the request's id. With the scorer that
/// only scores behind it, which the rotation leaves unasked, each is one
/// pick again and names no value.
#[test]
fn a_request_held_to_its_rules_workers_is_one_pick_where_its_place_is() {
    fn keyed_by_id(scorer: Option<&str>) -> &'static InProcess {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        let rid = KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        };
        document.bindings[0].routing_key = Some(RoutingKeySpec {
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

/// The time a hold ahead of the first decision takes is the request's:
/// its budget is counted from ahead of the hold. Under a picker that
/// takes turns, a rule that takes two milliseconds a worker spends a
/// budget of one millisecond ahead of a decision: the request is shed
/// under `budget`, and it takes no turn, neither of the list nor of the
/// workers its rule takes. The same request under the widest budget is
/// placed twice, on the first two turns of those workers: the third
/// worker, then the second.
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
        // The widest budget a request states, over seventy minutes: no
        // run of the case lasts so long.
        let roomy = PlaceRequest {
            budget_micros: u32::MAX,
            ..request
        };
        // The shed request turned no rotation: these two take the first
        // two turns of the workers the rule takes.
        let turns = [(); 2].map(|()| {
            let placement = engine.place(&roomy).expect("a placement");
            let placed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            list.iter().position(placed)
        });
        assert_eq!(turns, [Some(2), Some(1)], "{road}: the first turns");
    }
}
