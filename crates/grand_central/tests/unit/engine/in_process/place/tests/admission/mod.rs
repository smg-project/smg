//! The cases of the worker a call may be sent to: one that is ready and
//! that the route's own rule admits. They hold where a retry is placed,
//! how a call decides again past the targets it could not send to, three
//! decisions at most, and which workers its later decisions are held to.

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

/// A worker can be sent to while it is ready and its circuit breaker lets
/// requests through: either one alone holds a send back. The overload veto
/// does not: the decision that picked the worker read it.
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

/// A picker that places the worker at place 0 of its list by itself, takes
/// no word of a lease, and marks that worker not ready behind the read that
/// found it eligible.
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

/// Under a document whose session table alone takes a word on a lease, a
/// plain request's place is the whole answer on the pick's one read of its
/// worker, as under a document that takes no word: where its picker turned
/// its worker behind the pick, the request is placed on that worker all
/// the same, and no lease takes an id. So it is where the call asks the
/// request's key first, and where a decision is asked at once.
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

/// Under a document that keeps a sample and takes no word on a lease, a
/// plain request's place is the whole answer: where its picker turned its
/// worker behind the pick, the request is placed on that worker all the
/// same, and no lease takes an id.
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

/// A retry states the worker it tried: it is decided whole and placed on
/// another worker of its list.
///
/// The engine leaves out the one worker a retry names, by its id. The
/// classic router leaves out every rank at that worker's base address,
/// which the ranks of a data-parallel worker share
/// (`model_gateway/src/routers/common/placement.rs:1174-1179`, used at
/// `:568`). Over workers of one rank each, as here, the two agree.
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

/// A retry whose tried worker has left its list names no worker of it and
/// states its number alone. It takes no turn of the list: the first
/// attempts between such retries take the list's workers one after the
/// other, and the retries go round every worker of the list, at every
/// size.
///
/// The classic router gives a request that tried a worker an untried list
/// of its own, whether or not that worker is still listed
/// (`model_gateway/src/routers/common/placement.rs:1256-1269`), and its
/// policy takes a list's turn for a list named whole alone (`:1277`,
/// `model_gateway/src/policies/round_robin.rs:145`). The gateway states the
/// number as the count of the workers a request tried and names the ones
/// still listed (`model_gateway/src/routers/common/place_request.rs:33-44`,
/// `:94`).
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
        // As many first attempts as turn the list once for each worker but
        // one, and a retry behind each: the retries go a whole number of
        // times round the list.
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

/// A whole decision's targets are asked best first, and the first that can
/// be sent to is taken: ready, and let through by its circuit breaker. The
/// lease issued on the pick's first target says its dispatch on the target
/// taken, under that target's index.
///
/// The classic router sends to no other worker either. Its selection keeps
/// a worker that is available
/// (`model_gateway/src/routers/common/placement.rs:536-539`, over
/// `crates/worker/src/identity/basic.rs:438-443`), and where every worker
/// of a pool is vetoed it still takes one that is ready with its circuit
/// closed (`model_gateway/src/routers/common/overload.rs:59-61`, `:145`).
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

/// Where none of a decision's targets can be sent to, the lease its pick
/// was issued is given up by name at once, and the call decides again.
/// Over a list that holds no other worker the next decision names the same
/// workers, and after three decisions, each given up by name, the request
/// has no worker. Under a document none of whose stages takes a word, no
/// lease was issued and nothing is said.
///
/// The classic router answers no worker there too: its selection misses
/// where no candidate is available
/// (`model_gateway/src/routers/common/placement.rs:471-472`).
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

/// Where no target of a decision can be sent to, the call decides again and
/// leaves those targets out: the second decision names the workers behind
/// the first one's, the third the workers behind the second's, and the
/// first target that can be sent to is taken. A decision that takes no
/// target is given up by name before the next is made. A worker the
/// request's failed attempt was sent to is left out beside them.
///
/// The classic router has no pick to take back: it narrows a request's
/// workers to the available ones ahead of its policy
/// (`model_gateway/src/routers/common/placement.rs:536-539`, `:549-553`),
/// and runs its selection once more where a worker came free (`:457-482`).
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

    // A retry that tried the ninth worker is placed on the tenth.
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

/// A call makes three decisions at most, and those of a request that
/// states no rule are held to no worker. Over a list none of whose first
/// twelve workers can be sent to, the three decisions name them four by
/// four, each is given up by name, and the request has no worker. No fourth
/// decision names the workers behind them.
///
/// The classic router bounds its selection too: one pass, and one more
/// where a worker came free
/// (`model_gateway/src/routers/common/placement.rs:457-482`).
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

/// Under a picker that keeps no order, the route's own rule is asked of
/// the worker picked: a request whose first pick it admits pays one call
/// of it, on the worker the request is placed on, and the list is not
/// asked. A picker that takes turns asks the list first
/// ([`a_rule_that_takes_every_worker_takes_the_lists_turn`]): the picker
/// of the request's own profile, and not one of a profile that stands
/// beside it in the document.
///
/// The classic router asks a request's rule of the candidates ahead of its
/// policy (`accepted_by` in
/// `model_gateway/src/routers/common/placement.rs`). Both send to no
/// worker the rule refuses.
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

/// No request is placed on a worker the route's rule refuses. Behind the
/// first pick it refuses, the rule is asked of every worker of the list
/// once, in the list's order, and the call's next decision is held to the
/// workers it takes. That holds for a whole decision's targets, whose walk
/// asks the rule of a worker that is ready and of no other: the worker the
/// request is placed on is asked once more, as the pick it is. A place's
/// worker under `passthrough` is passed over with no second decision: the
/// rule is asked on of the list in its order, of each worker once, as far
/// as the first one it takes that is eligible.
///
/// The classic router sends to no worker its request's rule refuses either:
/// it narrows the candidates by the rule ahead of its policy
/// (`model_gateway/src/routers/common/placement.rs:504-509`).
#[test]
fn a_worker_the_routes_rule_refuses_is_passed_over() {
    // A place: the list's first worker is the pick of every plain request,
    // and the rule takes the sixth alone. The rule is asked of the place
    // and then of each worker behind it, once, as far as the sixth.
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

    // A whole decision: the first worker is not ready, and the rule takes
    // the sixth alone.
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

/// A plain single request under `bucket` is one pick, which names one
/// target and no alternate. No request is lost by that. A request whose
/// route's rule refuses the target is decided again inside its call, held
/// to the workers the rule takes, as a whole decision none of whose
/// targets can be sent to is. And a retry names the worker it tried, so
/// it is decided whole, where `not-tried` leaves that worker out while
/// another is left.
///
/// The classic router's retry does the same: the engines its request
/// tried step aside while another candidate is available
/// (`model_gateway/src/routers/common/placement.rs:1918-1938` at main
/// `79ddc1b0e`).
#[test]
fn a_bucket_single_whose_one_target_cannot_be_sent_to_goes_to_another_worker() {
    let engine = hosted(preset("bucket"));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    // The rule takes the sixth worker alone: wherever the pick's draw
    // lands, the request goes to the sixth.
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
    // A retry that tried the third worker: no draw lands on it again.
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

/// The place in `list` of the worker one request of `engine` is placed on,
/// under `admits`, its route's rule, where it states one.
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

/// [`placed_by`] for a request with no rule, or for one whose route's rule
/// refuses the worker at `refused` and no other.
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

/// A maker of fresh engines, each hosted for as long as the cases run.
type Fresh = fn() -> &'static InProcess;

/// The preset `name` with one more profile beside its own, which no
/// binding names: the preset `other`'s.
fn beside(name: &str, other: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    let mut lent = PolicySpec::preset(other).expect("a built-in preset");
    let unbound = lent.profiles.remove(other);
    let unbound = unbound.expect("the preset's profile");
    document.profiles.insert("unbound".into(), unbound);
    hosted(engine_of(&document))
}

/// Round robin's roads, each by a name and a maker of fresh engines: the
/// preset as it ships, whose plain request is a place, the preset with
/// `least-load` behind its picker, which a whole decision decides, the
/// preset beside a profile whose picker keeps no order, and the preset
/// with the scorer that only scores behind its picker. The rotation reads
/// no score, so that scorer is left unasked and the plain request is a
/// place again.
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

/// A rule that takes every worker narrows nothing: its request takes the
/// list's own turn, as one with no rule does. Six such requests over three
/// workers go where six requests with no rule go on a fresh engine of the
/// same shape, in the list's order, twice round, and the list's counter
/// moves once a request. Each pays four calls of its rule: the list's
/// three workers in the list's order, then the pick.
///
/// The gateway's classic selection answers so: a rule that refuses nobody
/// leaves its candidates as they were drawn, and the list keeps its name
/// (`select_pass` in `model_gateway/src/routers/common/placement.rs`).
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
        // The turns of a request with no rule, on a twin engine: the two
        // lists are their engines' first, and draw one start.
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
