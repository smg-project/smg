//! A route's rule asked on of the list in its order, under the crate's own
//! `passthrough`: a call that opens no hold where no profile of the
//! document holds a ruled request, the worker the held decision names too,
//! each
//! worker asked once as far as that place, a rule that finds no worker,
//! a refused pick decided again everywhere else, the request's budget,
//! and a placement that names no routing value.

use super::*;

/// Under a document none of whose pickers takes turns, and none of whose
/// scorers orders by its rows, a ruled request's
/// call opens no hold: the build's mark says so in one read
/// ([`Engine::some_hold_ahead`](crate::engine::framework::Engine::some_hold_ahead)),
/// and the request goes to its first ask at once. Its rule is still asked
/// of its pick, and decides. Under `passthrough`, whose every pick is the
/// list's first worker, a rule that refuses that worker is asked of the
/// pick and then on of the list in its order: it takes the second worker,
/// the request goes there, and the rule is asked of no worker behind it.
/// Under `random` no request of sixty-four goes to the refused worker, and
/// each one's last call of the rule is of the worker it goes to.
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
    // A document one of whose pickers takes turns is marked, though the
    // model's own does not: its call asks that picker's word of the model.
    let mixed = beside("random", "round_robin");
    assert!(mixed.spec().engine().some_hold_ahead());
}

/// The `passthrough` preset keeping a sample of its decisions: a pick its
/// request's rule refuses under it is decided again, held to the rule's
/// workers, as under every picker but the crate's own `passthrough`.
fn passthrough_sampled() -> &'static InProcess {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = 1;
    hosted(engine_of(&document))
}

/// The next word of a fixed sequence that begins at `word`.
fn stepped(word: &mut u64) -> u64 {
    *word ^= *word << 13;
    *word ^= *word >> 7;
    *word ^= *word << 17;
    *word
}

/// Under `passthrough` the rule asked on of the list names the worker the
/// call's next decision would name. The same lists go to the preset and to
/// the preset keeping a sample, whose refused pick is decided again, held
/// to the rule's workers: both place the request on one worker, or leave
/// it unplaced by one word. A seed sets each worker ready, not ready,
/// overloaded or with its breaker open, and says which workers the rule
/// takes. Every second seed's rule refuses the first worker that is
/// eligible, which is the pick. Each worker holds as many requests as its
/// place in the list. Where every worker the rule takes is over its
/// thresholds, the call's next decision goes to the one that holds the
/// fewest, and a tie is drawn by that decision's own seed: with no tie,
/// no draw stands between the two engines.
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
                    // A worker holds as many requests as its place: among
                    // workers over their thresholds the fewest is one
                    // worker, and no draw of a decision's seed names it.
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

/// The rule asked on of the list is asked of each worker once, ready or
/// not, as far as the first one it takes that is eligible, and of no
/// worker behind that one. A worker it takes that is not ready is passed.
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

/// Where the rule asked on takes no worker that is eligible, what it
/// answered is the call's hold: the workers ahead of the pick are asked
/// then, each worker of the list is asked once, and the call's next
/// decision answers among the workers the rule took, as before. Here they
/// are the first worker and the fifth, neither of them ready: the preset
/// keeping a sample leaves the request unplaced by the same word. A rule
/// that takes no worker at all sheds the request under its name, behind
/// one call for each worker.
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

    // No worker: one call each, and the shed under the rule's name.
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

/// A host's own picker that picks in a list's order: the crate's
/// `passthrough` under another name.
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

/// The rule is asked on of the list under the crate's own `passthrough`
/// alone, and only where the call holds no places and its document keeps
/// no record of the pick. Everywhere else a refused pick is decided
/// again: the rule is asked of the pick, then of every worker of the
/// list, then of the next decision's target. That is so under the preset
/// keeping a sample, and under a host's own picker that picks in the
/// list's order by another name. The mark is a profile's and no
/// document's: under a document that binds another model to a rotation,
/// the model whose own profile is `passthrough` has its rule asked on.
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

    // A document that binds another model to a rotation: the model's own
    // profile picks in order, so its call holds nothing ahead and the rule
    // is asked on. It takes the second and the fourth worker: the pick,
    // then the next.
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

/// The time the rule takes where it is asked on is the request's: a rule
/// that takes two milliseconds a worker spends a budget of one, and the
/// request is shed under `budget`, as the call's next ask shed it. The
/// same request under the widest budget goes to the second worker.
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

/// A request whose rule is asked on of its list is placed with no request
/// made, as one whose pick the rule takes is: its placement names no
/// routing value. Under `passthrough` with a routing key by the request's
/// own id on its binding, a request with no rule and one whose rule
/// refuses the first of four workers are each placed with no value named,
/// the second of them on the second worker. The same preset keeping a
/// sample decides the refused pick again, and that decision's placement
/// names the request's id.
#[test]
fn a_rule_asked_on_in_order_names_no_routing_value() {
    fn keyed_by_id(sampled: bool) -> &'static InProcess {
        let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
        document.generation = 1;
        let rid = KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        };
        document.bindings[0].routing_key = Some(RoutingKeySpec {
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
