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

/// Whether a rule of the cases below takes the worker at a place of a
/// list of some size.
type Takes = fn(usize, usize) -> bool;

/// The places a run of ruled requests is placed on, one a request: a fresh
/// engine of one of round robin's roads over a fresh list of `size`
/// workers, under the rule `takes`. The last worker the rule takes is
/// overloaded for a stretch of the run, so the list rests, moves and rests
/// again.
fn held_run(fresh: Fresh, size: usize, takes: Takes) -> Vec<usize> {
    let list = pool(size);
    let members = PublishedList::new(Arc::clone(&list));
    let engine = fresh();
    let ids: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let at = ids.iter().position(|held| *held == id);
        at.is_some_and(|at| takes(at, size))
    };
    let moved = (0..size).rev().find(|&at| takes(at, size));
    let moved = &list[moved.expect("the rule takes a worker")];
    let stretch = size + 2..2 * size;
    (0..3 * size + 7)
        .map(|turn| {
            moved.set_overloaded(stretch.contains(&turn));
            placed_by(engine, &list, &members, Some(&admits))
        })
        .collect()
}

/// A ruled request held to the workers its rule takes is placed on the
/// same worker on each of round robin's roads, request for request. Over a
/// list at rest the preset's pick is the turn of the set of the rule's
/// workers, named by the list's rows with no pass over the places, and a
/// whole decision held to the same places turns that set's rotation too.
/// While a worker of the rule's is overloaded the preset's pass picks, as
/// before, and the roads still read the same.
///
/// Fresh engines, one of each road, are asked the same run of requests
/// over lists of 3, 17, 64 and 200 workers, under four rules: one that
/// refuses the first worker, one that refuses every third, one that takes
/// the last two alone, and one that refuses the last.
#[test]
fn a_held_requests_turn_at_rest_is_the_whole_decisions_at_every_size() {
    let rules: [(&str, Takes); 4] = [
        ("all but the first", |at, _| at != 0),
        ("all but every third", |at, _| at % 3 != 1),
        ("the last two alone", |at, size| at + 2 >= size),
        ("all but the last", |at, size| at + 1 != size),
    ];
    for size in [3, 17, 64, 200] {
        for (rule, takes) in rules {
            // The preset first: its plain request is a place, and so is
            // its held one.
            let [(_, short), others @ ..] = turning();
            let placed = held_run(short, size, takes);
            assert!(
                placed.iter().all(|&at| takes(at, size)),
                "{size} workers, {rule}: the rule's workers alone"
            );
            for (road, fresh) in others {
                let whole = held_run(fresh, size, takes);
                assert_eq!(placed, whole, "{size} workers, {rule}: {road}");
            }
        }
    }
}

/// Over a list at rest no pass reads a worker for a held request's pick
/// ([`PASS_READS`](crate::engine::in_process::PASS_READS)), from the
/// list's first request on: the key of the rule's workers is folded from
/// the list's rows, and the pick is that set's turn. The rule's workers
/// still take turns: a whole number of rounds gives each the same count.
///
/// A request over a list one worker of which is overloaded is picked by
/// the pass, which reads each place the rule takes once, as before, and
/// the list rests again when that worker does. At 3, 16 and 64 workers,
/// under a rule that refuses the first.
#[test]
fn a_held_request_over_a_list_at_rest_is_picked_by_no_pass() {
    use crate::engine::in_process::PASS_READS;
    const ROUNDS: usize = 3;
    for size in [3, 16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let read = || {
            PASS_READS.with(|reads| reads.set(0));
            let at = placed_under(engine, &list, &members, Some(0));
            (PASS_READS.with(Cell::get), at)
        };
        let taken = size as u32 - 1;
        let mut turns = vec![0; size];
        for turn in 0..ROUNDS * (size - 1) {
            let (reads, at) = read();
            assert_eq!(reads, 0, "{size} workers, turn {turn}: no pass");
            turns[at] += 1;
        }
        let mut even = vec![ROUNDS; size];
        even[0] = 0;
        assert_eq!(turns, even, "{size} workers: a turn each a round");
        assert!(list[size - 1].set_overloaded(true));
        let (reads, at) = read();
        assert_eq!(reads, taken, "{size} workers: the pass, each place once");
        assert_ne!(at, size - 1, "{size} workers: no overloaded worker");
        assert!(list[size - 1].set_overloaded(false));
        assert_eq!(read().0, 0, "{size} workers: the list rests again");
    }
}

/// A rule that takes few workers of a long list asks the list nothing.
/// Behind a published state that moved the question asks every worker of
/// the list, which costs more than the reads of the rule's own workers,
/// so its pass reads those workers, as before.
///
/// Over 16 and 64 workers, under a rule that takes the last worker alone:
/// the pass reads that worker for each request. So it does behind a
/// request whose rule refuses the first worker alone, which asks the list
/// and reads no worker: the narrow rule takes no answer of the list.
#[test]
fn a_rule_that_takes_few_workers_of_a_long_list_asks_the_list_nothing() {
    use crate::engine::in_process::PASS_READS;
    for size in [16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let last = worker_id(list[size - 1].as_ref());
        let alone = |worker: &dyn Worker| worker_id(worker) == last;
        // The workers a pass reads for one request: under the rule that
        // refuses the first worker, or under the one that takes the last.
        let reads = |wide: bool| {
            PASS_READS.with(|reads| reads.set(0));
            let at = if wide {
                placed_under(engine, &list, &members, Some(0))
            } else {
                placed_by(engine, &list, &members, Some(&alone))
            };
            assert!(wide || at == size - 1, "{size} workers: the last alone");
            PASS_READS.with(Cell::get)
        };
        let unasked = [reads(false), reads(false)];
        assert_eq!(unasked, [1, 1], "{size} workers: its own worker read");
        let behind = [reads(true), reads(false), reads(false)];
        assert_eq!(behind, [0, 1, 1], "{size} workers: no answer taken");
    }
}

/// A host's own picker that takes turns and places by itself: the
/// crate's rotation under another name, with the trait's default pick
/// among a set ([`Picker::pick_among`]), which takes the first.
#[derive(Debug, Default)]
struct HostTurns(RoundRobin);

impl Lifecycle for HostTurns {}

impl Picker for HostTurns {
    fn name(&self) -> &'static str {
        "host-turns"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn takes_turns(&self) -> bool {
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

/// The pick among a rule's workers is the crate's own rotation's alone.
/// A host's own picker that takes turns and keeps the default pick among
/// a set has its ruled requests decided whole, as before, and its own
/// `pick` turns them: over three workers with the first refused, six
/// such requests go to the second and the third turn about. By the
/// default every one of them would go to the second.
#[test]
fn a_hosts_own_picker_that_takes_turns_still_turns_its_ruled_requests() {
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("host-turns", || Box::new(HostTurns::default()));
    added.expect("a free name");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("round_robin");
    profile.expect("the preset's profile").pick = "host-turns".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    let handle = engine.spec();
    let alone = matches!(handle.place_for(MODEL, Phase::Single), Place::Alone(_));
    assert!(alone, "one pick decides a plain request's place");
    assert!(handle.engine().some_take_turns(), "the picker takes turns");
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let six: Vec<usize> = (0..6)
        .map(|_| placed_under(engine, &list, &members, Some(0)))
        .collect();
    assert_eq!(six[0], 3 - six[1], "the second and the third: {six:?}");
    assert_eq!(six[..2], six[2..4], "turn about: {six:?}");
    assert_eq!(six[..2], six[4..], "turn about: {six:?}");
}

/// A rule that takes a worker when it is asked of the list and refuses
/// it as the pick of a request held ahead places no request on it: the
/// pick's answer stands. Under the preset, over three workers with the
/// first refused, the pick among the two others is the third. The rule
/// refuses it there, the call's next ask is decided whole among the
/// workers the hold kept, past the third, and the request goes to the
/// second. The rule pays five calls: the list's three, the pick, and the
/// second decision's target.
#[test]
fn a_held_pick_its_rule_refuses_is_decided_again_among_the_workers_held() {
    let engine = hosted(preset("round_robin"));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    // Call 4 is the pick's: the rule refuses whichever worker it is.
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        asked.borrow().len() != 4 && worker_id(worker) != id(0)
    };
    let placed = placed_by(engine, &list, &members, Some(&admits));
    assert_eq!(placed, 1, "the worker the pick did not name");
    let calls = [0, 1, 2, 2, 1].map(id);
    assert_eq!(*asked.borrow(), calls, "the list, the pick, the target");
}

/// Under a document none of whose pickers takes turns, a ruled request's
/// call opens no hold: the build's mark says so in one read
/// ([`Engine::some_take_turns`](crate::engine::framework::Engine::some_take_turns)),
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
        let turns = engine.spec().engine().some_take_turns();
        assert!(!turns, "{policy}: no picker of the document takes turns");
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
    assert!(mixed.spec().engine().some_take_turns());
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
    assert!(engine.spec().engine().some_take_turns());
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

/// The one worker of a long list the route's rule takes is found by the
/// call's second decision: the first names four others, the rule refuses
/// them, the rule is asked of the sixteen workers of the list, and the
/// second decision is held to the worker it takes.
///
/// The classic router places such a request too: it narrows the list by
/// the rule ahead of its policy
/// (`model_gateway/src/routers/common/placement.rs:504-509`).
#[test]
fn the_one_worker_a_rule_takes_in_a_long_list_is_found_by_the_second_decision() {
    let (engine, heard) = in_order(false);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let far = id(14);
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[14]));
    assert_eq!(calls.get(), 4 + 16 + 1, "four picks, the list, the pick");
    let mut said = given_up(id(0)).to_vec();
    said.push(("issued at 0".to_owned(), far));
    assert_eq!(heard.lock().as_slice(), said);
}

/// The call's later decisions are made among the workers the rule takes,
/// so the rule's one worker is placed where a decision over the whole list
/// never names it. A retry that tried it is handed it again: the filter of
/// tried workers is soft. Over its overload thresholds, it is answered by
/// the binding's rule for a list wholly over them: taken where the binding
/// falls back, shed as saturated where the binding sheds.
///
/// The classic router answers the same three ways: it narrows by the rule
/// first (`model_gateway/src/routers/common/placement.rs:504-509`), steps
/// the tried workers aside while another is left (`:556-576`), and falls
/// back over a pool that is all overloaded (`:577-579`).
#[test]
fn the_rules_only_worker_is_placed_though_tried_or_overloaded() {
    let engine = hosted(preset("passthrough"));
    let list = pool(5);
    let members = PublishedList::new(Arc::clone(&list));
    let only = worker_id(list[4].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == only;
    let tried = [only];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&retry).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[4]), "tried, and alone");
    drop(placement);

    list[4].set_overloaded(true);
    let first = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&first).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[4]), "the fallback");
    drop(placement);

    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let members = PublishedList::new(Arc::clone(&list));
    let first = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let Some(Unplaced::Shed { reason, .. }) = shedding.place(&first).err() else {
        panic!("a shed");
    };
    assert_eq!(reason, ShedReason::Saturated);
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

/// The places a call keeps are the list's places whose worker the rule
/// takes, ascending, each once, ready or not. Under a profile that draws,
/// sixty-four requests all land on workers the rule takes, and on more
/// than one of them.
#[test]
fn the_places_a_rule_takes_are_ascending_and_hold_every_later_pick() {
    let engine = hosted(preset("random"));
    let list = pool(64);
    list[3].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let thirds = || (0..64).step_by(3);
    let taken: BTreeSet<WorkerId> = thirds().map(|at| worker_id(list[at].as_ref())).collect();
    let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut call = Call::default();
    call.missed.push(worker_id(list[1].as_ref()));
    // A request that states no rule keeps no places.
    let unruled = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    hold_to_rule(&unruled, Some(members.lent()), None, &mut call.admitted).expect("no rule");
    assert_eq!(call.admitted, None);
    hold_to_rule(&request, Some(members.lent()), None, &mut call.admitted)
        .expect("the rule takes workers");
    let places: Vec<u32> = thirds().map(|at| at as u32).collect();
    assert_eq!(call.admitted.as_deref(), Some(&places[..]));

    let mut placed = BTreeSet::new();
    for turn in 0..64 {
        let placement = engine.place(&request).expect("a placement");
        assert!(taken.contains(&placement.id()), "turn {turn}");
        placed.insert(placement.id());
    }
    assert!(placed.len() > 1, "more than one of the rule's workers");
}

/// A keyed request whose owner the rule refuses is placed among the
/// workers the rule takes, and the key's next request under the same rule
/// lands on the same worker. A key that held one worker keeps it: its
/// request with no rule lands there as before. Under the sessions rule the
/// first decision names the key's pin alone, so every such request asks
/// the rule of the list: one call for the pin, sixteen for the list, one
/// for the pick. Under the hash ring the first decision names the owner
/// and three workers behind it, and the list is asked where the rule
/// refuses all four.
#[test]
fn a_keyed_request_whose_owner_the_rule_refuses_stays_on_one_worker() {
    for policy in ["manual", "consistent_hashing"] {
        let engine = hosted(preset(policy));
        let list = pool(16);
        let members = PublishedList::new(Arc::clone(&list));
        let mut by_list = 0;
        for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let keyed = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let owner = engine.place(&keyed).expect("a placement").id();
            let calls = Cell::new(0);
            let admits = |worker: &dyn Worker| {
                calls.set(calls.get() + 1);
                let id = worker_id(worker);
                id != owner && id.0 % 2 == owner.0 % 2
            };
            let ruled = PlaceRequest {
                admits: Some(&admits),
                ..keyed
            };
            let first = engine.place(&ruled).expect("a placement").id();
            assert!(first != owner && first.0 % 2 == owner.0 % 2, "{policy}");
            by_list += usize::from(calls.get() > 16);
            if policy == "manual" {
                assert_eq!(calls.get(), 1 + 16 + 1, "{key}");
            }
            let again = engine.place(&ruled).expect("a placement").id();
            assert_eq!(again, first, "{policy}, {key}");
            let unruled = engine.place(&keyed).expect("a placement").id();
            assert_eq!(unruled, owner, "{policy}, {key}: the key keeps its owner");
        }
        assert!(by_list > 0, "{policy}: no key asked the rule of the list");
    }
}

/// A fresh key whose first decision names workers the rule refuses keeps no
/// pin of them: the commit refused every target of that decision, and the
/// claim it made goes with it. The request is sent to the rule's one
/// worker, and that worker is the key's pin: the key's request with no rule
/// lands there.
///
/// The classic router pins no worker its rule refuses: it narrows the list
/// by the rule ahead of its policy (`Candidates::of`,
/// `model_gateway/src/routers/common/placement.rs`).
#[test]
fn a_fresh_key_keeps_no_pin_of_a_worker_its_rule_refused() {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.bindings[0].sessions.as_mut();
    rule.expect("the stock rule").assignment = Assignment::MinLoad;
    let engine = hosted(engine_of(&document));
    // Four idle workers and a busier one: the first decision names the four.
    let list = pool(5);
    list[4].increment_load();
    let members = PublishedList::new(Arc::clone(&list));
    let busy = worker_id(list[4].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == busy;
    let headers = [(MANUAL_SESSION_HEADER, "talk-fresh")];
    let keyed = PlaceRequest {
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let ruled = PlaceRequest {
        admits: Some(&admits),
        ..keyed
    };
    let mut placement = engine.place(&ruled).expect("a placement");
    placement.sent(Side::Single);
    assert_eq!(placement.id(), busy);
    let next = engine.place(&keyed).expect("a placement");
    assert_eq!(next.id(), busy, "the pin is the worker that served the key");
}

/// A call that holds nothing ahead of its first decision gives that decision
/// the request's whole budget, and a later
/// one what the call has left of it. A request none of whose budget is left
/// is shed under `budget`, with no further decision. A request that states
/// no budget is given none, and no instant is kept for it.
#[test]
fn a_later_decision_is_given_what_the_call_has_left_of_the_budget() {
    let slow = |list: &Arc<[Arc<dyn Worker>]>| {
        let far = worker_id(list[6].as_ref());
        move |worker: &dyn Worker| {
            thread::sleep(Duration::from_millis(2));
            worker_id(worker) == far
        }
    };
    let (engine, heard, budgets) = in_order_budgets(false);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let admits = slow(&list);
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[6]));
    let given = budgets.lock().clone();
    assert_eq!((given.len(), given[0]), (2, 10_000_000));
    // Less by the rule's calls at least, and not a tenth of the budget
    // gone: what is left of it, and no other number.
    let left = 9_000_000..=10_000_000 - 2_000;
    assert!(left.contains(&given[1]), "{given:?}");
    drop(placement);
    heard.lock().clear();

    let short = PlaceRequest {
        budget_micros: 1_000,
        ..request
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::Deadline,
        emptied_by: "budget",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&short).err(), Some(shed));
    let first = worker_id(list[0].as_ref());
    assert_eq!(heard.lock().as_slice(), given_up(first), "one decision");

    let unbounded = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut call = Call::default();
    assert_eq!(call.left(&unbounded), Ok(0));
    assert!(
        call.began.is_none(),
        "no clock for a request with no budget"
    );
}

/// A rule that takes a worker when it is asked of the list and refuses it
/// as a pick places no request on it: the pick's answer stands. The call
/// asks the list no second time, names the worker again while no other is
/// left, and ends with no worker.
#[test]
fn a_rule_that_changes_its_answer_places_no_request_on_a_refused_pick() {
    let (engine, heard) = in_order(false);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let calls = Cell::new(0);
    // Calls 5 to 12 are the list's walk: the sixth worker is taken there,
    // and nowhere else.
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        (5..=12).contains(&calls.get()) && worker_id(worker) == id(5)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(calls.get(), 4 + 8 + 2, "the list is asked once");
    assert_eq!(
        heard.lock().as_slice(),
        [given_up(id(0)), given_up(id(5)), given_up(id(5))].concat()
    );
}

/// A call whose first decision names workers that are not ready has its
/// route's rule asked of the list behind that decision, though the rule
/// refused nobody: a pick that is not ready is not asked of it, so such a
/// decision learns nothing of the rule. Over a list whose first twelve
/// workers are not ready, three decisions over the whole list name them
/// four by four, and the request had no worker though the thirteenth is
/// ready and the rule takes it. Held to that worker, the second decision
/// names it.
///
/// The classic router places it: it narrows the list by the rule
/// (`accepted_by`, `model_gateway/src/routers/common/placement.rs:474-483`
/// on main `77d6a42d3`) and picks among the workers that are available
/// (`:1338-1341` there).
#[test]
fn a_call_whose_first_picks_are_not_ready_is_held_to_the_rules_workers() {
    let (engine, heard) = in_order(false);
    let list = pool(13);
    for worker in &list[..12] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let far = id(12);
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[12]));
    assert_eq!(calls.get(), 13 + 1, "the list, then the pick");
    let mut said = given_up(id(0)).to_vec();
    said.push(("issued at 0".to_owned(), far));
    assert_eq!(heard.lock().as_slice(), said);
    drop(placement);
    heard.lock().clear();

    // A rule that takes that worker of the list and refuses it as a pick:
    // the list is asked once, and the third decision is the call's last.
    calls.set(0);
    let fickle = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        calls.get() <= 13 && worker_id(worker) == far
    };
    let request = PlaceRequest {
        admits: Some(&fickle),
        ..request
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(calls.get(), 13 + 2, "the list is asked once");
    let three = [0, 12, 12].map(|first| given_up(id(first)));
    assert_eq!(heard.lock().as_slice(), three.concat());
}

/// The rule is asked of the list while the call holds no decision: where it
/// panics there, the decision it refused was given up by name already, and
/// no lease is left behind.
#[test]
fn a_rule_that_panics_at_the_list_leaves_no_lease_behind() {
    let (engine, heard) = in_order(false);
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let first = worker_id(list[0].as_ref());
    let calls = Cell::new(0);
    // The four picks are refused, and the list's first worker panics.
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() <= 4, "this rule panics");
        false
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(heard.lock().as_slice(), given_up(first));
    assert_eq!(engine.unheard(), 0);
}

/// An ask is made of what its call's earlier asks handed on: the targets
/// they could not send to are left out of its decision, so it is not plain,
/// and the prompt's blocks are the ones the call's first making hashed.
#[test]
fn an_ask_is_made_of_what_its_call_handed_on() {
    let engine = preset("cache_aware");
    let tokens = (0..600).collect::<Vec<u32>>();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::None)
    };
    let mut call = Call::default();
    let document = engine.in_force();
    let blocks = {
        let first = Made::asked(engine.under(&document), &request, &call);
        assert!(first.plain().is_some());
        let facts = first.make(engine.standing_spec()).facts;
        assert!(!facts.block_hashes.is_empty());
        facts.block_hashes.as_ptr()
    };
    assert!(call.hashes.get().is_some(), "hashed in the call's cell");
    call.missed.push(WorkerId(3));
    let again = Made::asked(engine.under(&document), &request, &call);
    assert_eq!(again.plain(), None, "a missed target");
    let made = again.make(engine.standing_spec());
    assert_eq!(made.constraints.excluded, [WorkerId(3)]);
    assert!(
        ptr::eq(made.facts.block_hashes.as_ptr(), blocks),
        "hashed once a call"
    );
}
