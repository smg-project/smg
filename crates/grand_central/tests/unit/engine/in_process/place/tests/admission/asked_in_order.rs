//! After refusal, only built-in `passthrough` can continue in list order, and only without
//! held places or a record of the pick. The rule sees each worker from the pick once,
//! including unready workers, until it accepts an eligible one or reaches the end.
//! If none qualifies, workers before the pick are asked last. The answers restrict the next
//! decision to accepted workers. Accepting none sheds under `admits`.

use super::*;

/// With no picker taking turns and no scorer ordering by rows, one check rules out a prior hold.
#[test]
fn a_rule_is_asked_of_the_pick_where_no_picker_of_the_document_takes_turns() {
    for policy in ["passthrough", "random"] {
        let engine = hosted(preset(policy));
        let holds = engine.spec().engine().some_hold_ahead();
        assert!(!holds, "{policy}: no profile holds a ruled request");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let id = |at: usize| worker_id(list[at].as_ref());
        let asked = RefCell::new(Vec::new());
        let admits = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            worker_id(worker) != id(0)
        };
        if policy == "passthrough" {
            let placed = placed_by(engine, &list, &members, Some(&admits));
            assert_eq!(placed, 1, "{policy}");
            let calls = [0, 1].map(id);
            assert_eq!(*asked.borrow(), calls, "{policy}: the pick, then the next");
            continue;
        }
        for turn in 0..64 {
            let placed = placed_by(engine, &list, &members, Some(&admits));
            assert_ne!(placed, 0, "{policy}, turn {turn}");
            assert_eq!(asked.borrow().last(), Some(&id(placed)), "{policy}");
        }
    }
    // A rotation anywhere in the spec requires checking the model's own profile.
    let mixed = beside("random", "round_robin");
    assert!(mixed.spec().engine().some_hold_ahead());
}

/// Sampling forces a new decision on refusal, giving a reference for the ordered walk.
fn passthrough_sampled() -> &'static InProcess {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = 1;
    hosted(engine_of(&document))
}

fn stepped(word: &mut u64) -> u64 {
    *word ^= *word << 13;
    *word ^= *word >> 7;
    *word ^= *word << 17;
    *word
}

/// Both paths must agree on the worker or the reason placement failed.
#[test]
fn a_rule_asked_on_in_order_places_where_the_held_decision_does() {
    let engines = [hosted(preset("passthrough")), passthrough_sampled()];
    for (workers, salt) in [(3_usize, 3_u64), (8, 8), (16, 16), (17, 17), (64, 64)] {
        for seed in 0..96_u64 {
            let mut word = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
            let states: Vec<u64> = (0..workers).map(|_| stepped(&mut word) % 8).collect();
            let mut takes: Vec<bool> = (0..workers)
                .map(|_| !stepped(&mut word).is_multiple_of(3))
                .collect();
            let pick = states.iter().position(|state| *state > 2);
            if let (0, Some(pick)) = (seed % 2, pick) {
                takes[pick] = false;
            }
            let answers = engines.map(|engine| {
                let list = pool(workers);
                for (at, (worker, state)) in list.iter().zip(&states).enumerate() {
                    // When all accepted workers are overloaded, the fewest requests in flight wins.
                    // Distinct loads prevent a tie broken by each decision's own seed.
                    (0..at).for_each(|_| worker.increment_load());
                    match *state {
                        0 => {
                            worker.set_status(WorkerStatus::NotReady);
                        }
                        1 => {
                            worker.set_overloaded(true);
                        }
                        2 => trip(worker),
                        _ => {}
                    }
                }
                let members = PublishedList::new(Arc::clone(&list));
                let ids: Vec<_> = list
                    .iter()
                    .map(|worker| worker_id(worker.as_ref()))
                    .collect();
                let asked = RefCell::new(Vec::new());
                let admits = |worker: &dyn Worker| {
                    let at = ids.iter().position(|id| *id == worker_id(worker));
                    let at = at.expect("a worker of the list");
                    asked.borrow_mut().push(at);
                    takes[at]
                };
                let request = PlaceRequest {
                    admits: Some(&admits),
                    ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
                };
                let placed = engine.place(&request).map(|placement| {
                    let placed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
                    list.iter().position(placed)
                });
                (placed, asked.take())
            });
            let [(plain, asked), (sampled, asked_again)] = answers;
            assert_eq!(
                plain, sampled,
                "{workers} workers, seed {seed}: states {states:?}, the rule takes \
                 {takes:?}, asked of {asked:?} and, keeping a sample, of {asked_again:?}"
            );
        }
    }
}

#[test]
fn a_rule_asked_on_in_order_is_asked_once_of_each_worker_as_far_as_its_place() {
    let engine = hosted(preset("passthrough"));
    let list = pool(16);
    list[5].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let taken = [id(5), id(9), id(12)];
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        taken.contains(&worker_id(worker))
    };
    let placed = placed_by(engine, &list, &members, Some(&admits));
    assert_eq!(placed, 9, "the first worker the rule takes that is ready");
    let calls: Vec<_> = (0..10).map(id).collect();
    assert_eq!(*asked.borrow(), calls, "each once, none behind the place");
}

#[test]
fn a_rule_asked_on_in_order_that_finds_no_worker_is_the_calls_hold() {
    let engine = hosted(preset("passthrough"));
    let list = pool(6);
    list[0].set_status(WorkerStatus::NotReady);
    list[4].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let taken = [id(0), id(4)];
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let unplaced = engine.place(&request).err();
    let calls = [1, 2, 3, 4, 5, 0].map(id);
    assert_eq!(*asked.borrow(), calls, "the pick, the rest, the one ahead");
    let quiet = |worker: &dyn Worker| taken.contains(&worker_id(worker));
    let sampled = passthrough_sampled();
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest {
        admits: Some(&quiet),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert!(unplaced.is_some(), "no worker the rule takes is ready");
    assert_eq!(unplaced, sampled.place(&request).err());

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
    let calls: Vec<_> = (0..6).map(id).collect();
    assert_eq!(*asked.borrow(), calls, "the pick, then the list behind it");
}

#[derive(Debug)]
struct HostOrder(Passthrough);

impl Lifecycle for HostOrder {}

impl Picker for HostOrder {
    fn name(&self) -> &'static str {
        "host-order"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn asks_every_worker(&self) -> bool {
        true
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.0.pick_alone(pool, keep)
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.0.pick(facts, candidates, kept, scores, band, out);
    }
}

/// Here sampling or a host picker makes the rule check the full list and then the new target.
#[test]
fn a_refused_pick_is_decided_again_but_under_the_crates_own_passthrough() {
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("host-order", || Box::new(HostOrder(Passthrough)));
    added.expect("a free name");
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("passthrough");
    profile.expect("the preset's profile").pick = "host-order".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let hosts = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    for (road, engine) in [("a sample", passthrough_sampled()), ("a host's", hosts)] {
        let list = pool(6);
        let members = PublishedList::new(Arc::clone(&list));
        let id = |at: usize| worker_id(list[at].as_ref());
        let sixth = id(5);
        let asked = RefCell::new(Vec::new());
        let admits = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            worker_id(worker) == sixth
        };
        let placed = placed_by(engine, &list, &members, Some(&admits));
        assert_eq!(placed, 5, "{road}");
        let calls: Vec<_> = [0].into_iter().chain(0..6).chain([5]).map(id).collect();
        assert_eq!(
            *asked.borrow(),
            calls,
            "{road}: the pick, the list, the target"
        );
    }

    // Another model's rotation leaves this profile eligible to continue in order.
    let engine = beside("passthrough", "round_robin");
    assert!(engine.spec().engine().some_hold_ahead());
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let taken = [id(1), id(3)];
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        taken.contains(&worker_id(worker))
    };
    let placed = placed_by(engine, &list, &members, Some(&admits));
    assert_eq!(placed, 1, "the next worker the rule takes");
    assert_eq!(*asked.borrow(), [0, 1].map(id), "the pick, then the next");
}

/// The budget check after the walk covers time spent in the rule.
#[test]
fn a_rule_asked_on_in_order_spends_the_requests_budget() {
    let engine = hosted(preset("passthrough"));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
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
    let shed = Unplaced::Shed {
        reason: ShedReason::Deadline,
        emptied_by: "budget",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let roomy = PlaceRequest {
        budget_micros: u32::MAX,
        ..request
    };
    let placement = engine.place(&roomy).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[1]));
}

/// Here the ordered walk builds no request, so even the configured ID yields no routing key.
#[test]
fn a_rule_asked_on_in_order_names_no_routing_value() {
    fn keyed_by_id(sampled: bool) -> &'static InProcess {
        let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
        document.generation = 1;
        let rid = KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        };
        document.view.routing_key = Some(RoutingKeySpec {
            sources: vec![rid],
            strip_lineage: false,
        });
        if sampled {
            document.explain.sample = 1;
        }
        hosted(engine_of(&document))
    }
    for sampled in [false, true] {
        let engine = keyed_by_id(sampled);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let first = worker_id(list[0].as_ref());
        let admits = |worker: &dyn Worker| worker_id(worker) != first;
        let named = |admits: Option<WorkerRule<'_>>| {
            let request = PlaceRequest {
                request_id: Some("request-1"),
                admits,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let placement = engine.place(&request).expect("a placement");
            let at = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            let place = list.iter().position(at).expect("a worker of the list");
            (place, placement.routing_key.map(str::to_owned))
        };
        if sampled {
            let id = Some("request-1".to_owned());
            assert_eq!(named(Some(&admits)), (1, id), "decided again");
        } else {
            assert_eq!(named(None), (0, None), "no rule");
            assert_eq!(named(Some(&admits)), (1, None), "asked on");
        }
    }
}
