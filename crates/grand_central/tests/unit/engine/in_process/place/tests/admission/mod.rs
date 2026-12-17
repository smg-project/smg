//! A send requires a ready worker. Any route rule must also admit that worker.
//! A call gets at most three decisions. Try a whole decision's targets best first.
//! If none can take the request, give up any lease by name before deciding again.
//! With `not-tried`, skip missed and tried workers while alternatives remain.
//! Without a route rule, later decisions have no admission hold.
//! Classic selection applies the rule before the policy and has no pick to undo.
//! After finding nobody available it tries once more if an accepted worker comes free.
//! Even if all workers are vetoed, fallback still needs a ready worker whose breaker allows it.

use super::*;
use crate::{
    engine::sticky_sessions::SessionVerdict,
    policies::{passthrough::Passthrough, round_robin::RoundRobin},
    tracking::lease::LeaseId,
};

mod asked_in_order;
mod held_picks;
mod later_decisions;
mod ruled_turns;
mod takes_no_worker;

/// The decision checks overload. Send readiness checks status and the circuit breaker.
#[test]
fn a_worker_is_ready_by_its_status_and_its_breaker() {
    let list = pool(2);
    let (worker, tripped) = (&list[0], &list[1]);
    assert!(ready(worker.as_ref()));
    worker.set_overloaded(true);
    assert!(
        ready(worker.as_ref()),
        "the overload veto is the decision's"
    );
    worker.set_status(WorkerStatus::NotReady);
    assert!(!ready(worker.as_ref()));

    for _ in 0..64 {
        if !tripped.circuit_breaker_can_execute() {
            break;
        }
        tripped.record_circuit_breaker_outcome(false);
    }
    assert!(tripped.routing_state().healthy, "still ready by its status");
    assert!(
        !ready(tripped.as_ref()),
        "an open breaker holds a send back"
    );
}

/// This picker hears no lease events. It marks worker 0 unready just after the eligibility check.
#[derive(Debug)]
struct Turns(Arc<dyn Worker>);

impl Lifecycle for Turns {}

impl Picker for Turns {
    fn name(&self) -> &'static str {
        "turns"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn pick_alone(&self, _: &PoolWord<'_>, keep: &mut dyn FnMut(usize) -> bool) -> Option<usize> {
        let kept = keep(0);
        if kept {
            self.0.set_status(WorkerStatus::NotReady);
        }
        kept.then_some(0)
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }
}

/// When only the session table hears leases, a plain request needs one worker read,
/// whether the call asks for the key first or goes straight to a decision.
#[test]
fn a_place_under_a_table_that_alone_takes_a_word_stands_where_its_worker_turned() {
    for ahead in [true, false] {
        let list = pool(2);
        let first = Arc::clone(&list[0]);
        let mut stages = StageRegistry::builtin();
        let added = stages.picker("turns", move || Box::new(Turns(Arc::clone(&first))));
        added.expect("a free name");
        let mut document = PolicySpec::preset("random").expect("a built-in preset");
        let profile = document.profiles.get_mut("random");
        profile.expect("the preset's profile").pick = "turns".into();
        let spec = AppliedSpec::validate_in(&ruled_ahead(document), &stages, &[]);
        let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
        let hears = engine.in_force().hears_leases();
        let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
        assert!(hears && !beside, "the session table alone takes a word");
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        let placement = if ahead {
            engine.place(&request)
        } else {
            single(engine.loaded(), &request, Some(lent), &mut Call::default())
        };
        let placement = placement.expect("a placement");
        assert!(!ready(list[0].as_ref()), "the pick turned its worker");
        assert!(
            Arc::ptr_eq(&placement.worker, &list[0]),
            "asked ahead: {ahead}: the worker the pick turned"
        );
        let ids = engine.leases.0.load(atomic::Ordering::Relaxed);
        assert_eq!(ids, LeaseId::OWN, "asked ahead: {ahead}: no id taken");
    }
}

/// Sampling alone requires neither a second worker read nor a lease ID for a plain request.
#[test]
fn a_place_under_a_document_that_takes_no_word_stands_where_its_worker_turned() {
    let list = pool(2);
    let first = Arc::clone(&list[0]);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("turns", move || Box::new(Turns(Arc::clone(&first))));
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "turns".into();
    document.explain.sample = 1;
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    let sampled = engine.in_force().samples;
    let hears = engine.in_force().hears_leases();
    assert!(sampled && !hears, "a sample and no word");
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placement = engine.place(&request).expect("a placement");
    assert!(!ready(list[0].as_ref()), "the pick turned its worker");
    assert!(
        Arc::ptr_eq(&placement.worker, &list[0]),
        "the worker the pick turned"
    );
    let ids = engine.leases.0.load(atomic::Ordering::Relaxed);
    assert_eq!(ids, LeaseId::OWN, "no id taken");
}

/// With one rank per worker, excluding the tried ID agrees with classic selection,
/// which checks all ranks by base address. Round robin decides this retry whole.
#[test]
fn a_retry_is_placed_past_the_worker_it_tried() {
    let engine = hosted(preset("round_robin"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let tried = [worker_id(list[0].as_ref())];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for _ in 0..4 {
        let placement = engine.place(&retry).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[1]));
        assert_eq!(placement.id(), worker_id(list[1].as_ref()));
    }
}

/// The gateway counts tried engines even if they left, but names only listed workers.
/// Classic gives this retry a separate list so it cannot advance the original rotation.
#[test]
fn a_retry_whose_tried_worker_left_the_list_takes_no_turn_of_it() {
    for workers in [4, DRAW_FROM, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let first = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        let retry = PlaceRequest {
            attempt: 1,
            ..PlaceRequest::of(MODEL, first.lists)
        };
        let at = |request: &PlaceRequest<'_>| {
            let placement = engine.place(request).expect("a placement");
            let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            list.iter().position(taken).expect("a worker of the list")
        };
        // Use complete retry rounds so each worker must get the same share.
        let requests = workers * (workers - 1);
        let (mut firsts, mut retries) = (Vec::new(), vec![0_usize; workers]);
        for _ in 0..requests {
            firsts.push(at(&first));
            retries[at(&retry)] += 1;
        }
        let in_turn: Vec<usize> = (0..requests)
            .map(|turn| (firsts[0] + turn) % workers)
            .collect();
        assert_eq!(firsts, in_turn, "{workers} workers: the first attempts");
        let shares = vec![workers - 1; workers];
        assert_eq!(retries, shares, "{workers} workers: the retries");
    }
}

/// Issue the lease on the first target and record dispatch at the index actually taken.
#[test]
fn the_first_target_that_can_be_sent_to_is_taken() {
    let (engine, heard) = in_order(false);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for worker in &list[..2] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut placement = engine.place(&request).expect("a placement");
    let (first, taken) = (worker_id(list[0].as_ref()), worker_id(list[2].as_ref()));
    assert!(Arc::ptr_eq(&placement.worker, &list[2]));
    assert_eq!(placement.id(), taken);
    assert!(placement.owes_events());
    placement.sent(Side::Single);
    assert_eq!(
        heard.lock().as_slice(),
        [
            ("issued at 0".to_owned(), first),
            ("dispatched at 2".to_owned(), taken)
        ]
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With no alternative the next decision can repeat the targets. If no stage hears
/// leases, there is no lease to issue or give up.
#[test]
fn a_decision_no_target_of_which_can_be_sent_to_is_given_up_by_name() {
    let (engine, heard) = in_order(false);
    let list = pool(3);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    let first = worker_id(list[0].as_ref());
    assert_eq!(
        heard.lock().as_slice(),
        [given_up(first), given_up(first), given_up(first)].concat()
    );

    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let profile = document.profiles.get_mut("round_robin");
    let filters = &mut profile.expect("the preset's profile").filter;
    filters.retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    let quiet = hosted(engine_of(&document));
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    assert_eq!(quiet.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!((quiet.faults(), quiet.unheard()), (0, 0));
}

#[test]
fn a_call_decides_again_past_the_targets_it_could_not_send_to() {
    let (engine, heard) = in_order(false);
    let list = pool(14);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[8]));
    placement.sent(Side::Single);
    let mut said = [given_up(id(0)), given_up(id(4))].concat();
    said.push(("issued at 0".to_owned(), id(8)));
    said.push(("dispatched at 0".to_owned(), id(8)));
    assert_eq!(heard.lock().as_slice(), said);
    drop(placement);
    heard.lock().clear();

    let tried = [id(8)];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&retry).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[9]));
    assert_eq!(
        heard.lock()[..4],
        [given_up(id(0)), given_up(id(4))].concat()
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_call_makes_three_decisions_at_most() {
    let (engine, heard) = in_order(false);
    let list = pool(16);
    for worker in &list[..12] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(
        heard.lock().as_slice(),
        [given_up(id(0)), given_up(id(4)), given_up(id(8))].concat()
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The request's own profile determines whether to check the list before picking.
/// Here an accepted first pick costs one rule call even beside a turn-taking profile.
#[test]
fn the_routes_rule_is_asked_of_the_pick_alone_while_it_admits_it() {
    let engines = [
        ("random", hosted(preset("random"))),
        ("passthrough", hosted(preset("passthrough"))),
        ("random beside a rotation", beside("random", "round_robin")),
    ];
    for (policy, engine) in engines {
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let asked = RefCell::new(Vec::new());
        let admits = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            true
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        for turn in 1..=8 {
            let placement = engine.place(&request).expect("a placement");
            assert_eq!(asked.borrow().len(), turn, "{policy}: one call a request");
            assert_eq!(asked.borrow().last(), Some(&placement.id()), "{policy}");
        }
    }
}

#[test]
fn a_worker_the_routes_rule_refuses_is_passed_over() {
    // After a refusal, passthrough continues in order to the first eligible worker
    // the rule accepts, without a second decision.
    let engine = hosted(preset("passthrough"));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let sixth = id(5);
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        worker_id(worker) == sixth
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[5]));
    let calls: Vec<_> = (0..6).map(id).collect();
    assert_eq!(*asked.borrow(), calls);

    // Only ready targets face the rule here. If none pass, check the list, then recheck the pick.
    let (engine, heard) = in_order(false);
    let list = pool(8);
    list[0].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let sixth = id(5);
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        worker_id(worker) == sixth
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[5]));
    let calls: Vec<_> = (1..4).chain(0..8).chain([5]).map(id).collect();
    assert_eq!(*asked.borrow(), calls);
    placement.sent(Side::Single);
    let mut said = given_up(id(0)).to_vec();
    said.push(("issued at 0".to_owned(), id(5)));
    said.push(("dispatched at 0".to_owned(), id(5)));
    assert_eq!(heard.lock().as_slice(), said);
}

/// A plain bucket pick has no alternate. After refusal, decide again if the rule
/// admits any workers. A retry naming a tried worker gets a whole decision.
#[test]
fn a_bucket_single_whose_one_target_cannot_be_sent_to_goes_to_another_worker() {
    let engine = hosted(preset("bucket"));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let sixth = id(5);
    let admits = |worker: &dyn Worker| worker_id(worker) == sixth;
    let ruled = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for _ in 0..32 {
        let placement = engine.place(&ruled).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &list[5]));
    }
    let tried = [id(2)];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for _ in 0..64 {
        let placement = engine.place(&retry).expect("a placement");
        assert_ne!(placement.id(), id(2));
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

fn placed_by(
    engine: &'static InProcess,
    list: &[Arc<dyn Worker>],
    members: &PublishedList,
    admits: Option<WorkerRule<'_>>,
) -> usize {
    let request = PlaceRequest {
        admits,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    list.iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker))
        .expect("a worker of the list")
}

fn placed_under(
    engine: &'static InProcess,
    list: &[Arc<dyn Worker>],
    members: &PublishedList,
    refused: Option<usize>,
) -> usize {
    let refused = refused.map(|at| worker_id(list[at].as_ref()));
    let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused;
    let rule: Option<WorkerRule<'_>> = refused.is_some().then_some(&admits);
    placed_by(engine, list, members, rule)
}

type Fresh = fn() -> &'static InProcess;

/// The second profile has no binding, so only the first can govern a request.
fn beside(name: &str, other: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    let mut lent = PolicySpec::preset(other).expect("a built-in preset");
    let unbound = lent.profiles.remove(other);
    let unbound = unbound.expect("the preset's profile");
    document.profiles.insert("unbound".into(), unbound);
    hosted(engine_of(&document))
}

/// Round robin ignores scores. A score-only stage like this least-cost scorer can
/// therefore be skipped, while least-load requires a whole decision.
fn turning() -> [(&'static str, Fresh); 4] {
    fn scoring() -> InProcess {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        let profile = document.profiles.get_mut("round_robin");
        profile
            .expect("the preset's profile")
            .score
            .push("least-load".into());
        engine_of(&document)
    }
    fn scored() -> &'static InProcess {
        hosted(scoring())
    }
    fn beside_a_draw() -> &'static InProcess {
        beside("round_robin", "random")
    }
    fn costing() -> InProcess {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
            "unreported":"missing-as-zero"}}"#;
        let profile = document.profiles.get_mut("round_robin");
        let profile = profile.expect("the preset's profile");
        profile
            .score
            .push(serde_json::from_str(cost).expect("a scorer"));
        engine_of(&document)
    }
    fn costed() -> &'static InProcess {
        hosted(costing())
    }
    let alone = |engine: &InProcess| {
        matches!(
            engine.spec().place_for(MODEL, Phase::Single),
            Place::Alone(_)
        )
    };
    assert!(alone(&preset("round_robin")), "the preset is a place");
    assert!(!alone(&scoring()), "a profile that scores is no place");
    assert!(alone(&costing()), "a scorer left unasked leaves a place");
    [
        ("the preset", || hosted(preset("round_robin"))),
        ("the preset with a scorer", scored),
        ("the preset beside a draw", beside_a_draw),
        ("the preset with a scorer left unasked", costed),
    ]
}

/// As in classic selection, accepting everyone preserves the list's identity and rotation.
#[test]
fn a_rule_that_takes_every_worker_takes_the_lists_turn() {
    for (road, fresh) in turning() {
        let list = pool(3);
        let members = PublishedList::new(Arc::clone(&list));
        let engine = fresh();
        let id = |at: usize| worker_id(list[at].as_ref());
        let asked = RefCell::new(Vec::new());
        let everyone = |worker: &dyn Worker| {
            asked.borrow_mut().push(worker_id(worker));
            true
        };
        let word = &engine.members_of(members.lent()).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let six: Vec<usize> = (0..6)
            .map(|_| placed_by(engine, &list, &members, Some(&everyone)))
            .collect();
        // Each engine must see its list first so both draw the same starting turn.
        let twin = fresh();
        let twins = pool(3);
        let lent = PublishedList::new(Arc::clone(&twins));
        let plain: Vec<usize> = (0..6)
            .map(|_| placed_by(twin, &twins, &lent, None))
            .collect();
        let in_turn: Vec<usize> = (0..6).map(|turn| (plain[0] + turn) % 3).collect();
        assert_eq!(plain, in_turn, "{road}: in the list's order");
        assert_eq!(six, plain, "{road}: as with no rule");
        let turns = word.load(atomic::Ordering::Relaxed) - before;
        assert_eq!(turns, 6, "{road}: a turn a request");
        let calls = six.iter().flat_map(|&pick| (0..3).chain([pick]));
        let calls: Vec<WorkerId> = calls.map(id).collect();
        assert_eq!(*asked.borrow(), calls, "{road}: the list, then the pick");
    }
}
