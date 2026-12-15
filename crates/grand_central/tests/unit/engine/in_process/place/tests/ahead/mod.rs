//! The cases of a single request's place asked ahead of the request's
//! maker ([`place_ahead`]): which documents have the call ask it first,
//! that its pick is the one a decision makes, once a request, and what a
//! request it does not place is asked behind it. The cases of a document
//! that matches by a fact of the request stand apart ([`by_request`]):
//! there the pick is under the binding a request's own facts find. So do
//! the cases of a retry's place, which is picked on its call's first ask
//! and behind its maker ([`retried`]).

use super::*;
use crate::{
    engine::in_process::{document::SingleFirst, lists::ListCell},
    tracking::lease::LeaseId,
};

mod by_request;
mod lost;
mod met_demand;
mod retried;
mod unmet_demand;

/// A picker that places by itself and takes turns of the pool's word: each
/// pick alone steps the word once, whether or not it keeps a worker, and
/// no whole decision steps it. A whole decision of it names the workers the
/// filters keep, in the list's order, and notes the budget it was given.
/// It takes `hears` of a lease's words, and `panics` makes its pick alone
/// panic. `slow` makes that pick take two milliseconds.
#[derive(Debug)]
struct ByTurn {
    hears: EventSet,
    panics: bool,
    slow: bool,
    budgets: Budgets,
}

impl Lifecycle for ByTurn {
    fn hears(&self) -> EventSet {
        self.hears
    }
}

impl Picker for ByTurn {
    fn name(&self) -> &'static str {
        "by-turn"
    }

    // A picker that places by itself refuses by no report.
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
        assert!(!self.panics, "this picker panics");
        if self.slow {
            thread::sleep(Duration::from_millis(2));
        }
        let turn = pool.word.fetch_add(1, atomic::Ordering::Relaxed) as usize % pool.rows.max(1);
        keep(turn).then_some(turn)
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        self.budgets.lock().push(facts.budget_micros);
        push_drawn(candidates, kept, out);
    }
}

/// The `random` preset with [`ByTurn`] in its pick's place, and the budget
/// each of its whole decisions was given.
fn by_turn(hears: EventSet, panics: bool) -> (&'static InProcess, Budgets) {
    by_turn_at(hears, panics, false)
}

/// [`by_turn`] with a picker whose pick alone is `slow` ([`ByTurn::slow`]).
fn by_turn_at(hears: EventSet, panics: bool, slow: bool) -> (&'static InProcess, Budgets) {
    let budgets = Budgets::default();
    let told = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("by-turn", move || {
        Box::new(ByTurn {
            hears,
            panics,
            slow,
            budgets: Arc::clone(&told),
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "by-turn".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), budgets)
}

/// What the document in force on `engine` has a single request over a list
/// asked first.
fn first_under(engine: &InProcess) -> SingleFirst {
    engine.in_force().single_first
}

/// Whether one pick decides the place of [`MODEL`] under `engine`.
fn alone_under(engine: &InProcess) -> bool {
    matches!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::Alone(_)
    )
}

/// The place in `list` of the worker `placement` names.
fn place_in(list: &[Arc<dyn Worker>], placement: &Placement<'_>) -> usize {
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    list.iter().position(taken).expect("a worker of the list")
}

/// A document says once what its single requests are asked first. Under
/// the three presets one pick decides and no lease follows, it is the
/// place. A preset whose place asks more than a pick has a decision asked,
/// and so has `bucket`, whose one pick takes a lease. The preset that names
/// a target source is asked the worker a request names. Where one pick
/// decides the place and the document asks more of it, a decision is asked
/// too: a sample kept, a stage that takes a word on a lease. Where a
/// session table alone takes one, the request's key is asked. The same
/// picker that takes no word has the place asked.
#[test]
fn a_document_says_what_a_single_request_is_asked_first() {
    for name in ["round_robin", "random", "passthrough"] {
        let engine = preset(name);
        assert!(alone_under(&engine), "{name}");
        assert_eq!(first_under(&engine), SingleFirst::Place, "{name}");
    }
    for name in ["least_load", "cache_aware", "prefix_hash"] {
        let engine = preset(name);
        assert!(!alone_under(&engine), "{name}");
        assert_eq!(first_under(&engine), SingleFirst::Decision, "{name}");
    }
    // The preset whose sessions rule alone stands in the way of one pick
    // is asked a request's key ([`super::key_first`] holds each test of the
    // word).
    let keyed = preset("manual");
    assert!(!alone_under(&keyed), "manual");
    assert_eq!(first_under(&keyed), SingleFirst::Key, "manual");
    // The preset whose picker draws two rows is asked that draw
    // ([`super::drawn`] holds each test of the word).
    let drawn = preset("power_of_two");
    assert!(!alone_under(&drawn), "power_of_two");
    assert_eq!(first_under(&drawn), SingleFirst::Drawn, "power_of_two");
    // One pick decides `bucket`'s single place, and that pick takes the
    // lease its scorer books by: a decision is asked.
    let booked = preset("bucket");
    assert!(alone_under(&booked), "bucket");
    assert_eq!(first_under(&booked), SingleFirst::Decision, "bucket");
    let named = preset("consistent_hashing");
    assert_eq!(first_under(&named), SingleFirst::Target);

    let mut sampled = PolicySpec::preset("round_robin").expect("a built-in preset");
    sampled.explain.sample = 1;
    let sampled = engine_of(&sampled);
    let ruled = PolicySpec::preset("round_robin").expect("a built-in preset");
    let ruled = engine_of(&ruled_ahead(ruled));
    let (hearing, _) = by_turn(EventSet::LEASE, false);
    let more = [(&sampled, "a sample"), (hearing, "a stage's word")];
    for (engine, why) in more {
        assert!(alone_under(engine), "{why}: one pick decides the place");
        assert_eq!(first_under(engine), SingleFirst::Decision, "{why}");
    }
    // The table's word alone: one pick decides the place of a binding
    // that states no rule, and the document has a request's key asked.
    assert!(alone_under(&ruled), "one pick decides the place");
    assert_eq!(first_under(&ruled), SingleFirst::Key, "the table's word");
    let (silent, _) = by_turn(EventSet::NONE, false);
    assert!(alone_under(silent), "one pick decides the place");
    assert_eq!(first_under(silent), SingleFirst::Place);
}

/// A canary draws its requests by a fact of each, so one pick decides no
/// place of its binding and its document has a decision asked first. A
/// rotation whose canary takes every request has the call place each plain
/// request where the canary's profile sends it: on the idle worker, where
/// the rotation's own turns would pass through all four. The same binding
/// with no canary has the place asked.
#[test]
fn a_canarys_binding_has_a_decision_asked_first() {
    let text = r#"{
      "apiVersion": "smg.policy/v1",
      "profiles": {
        "live": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "round-robin" },
        "next": { "filter": ["healthy", "not-overloaded", "not-tried"], "score": ["least-requests"], "pick": "best" }
      },
      "bindings": [
        { "match": { "model": "*" }, "profile": "live", "canary": { "profile": "next", "percent": 100 } }
      ]
    }"#;
    let mut document: PolicySpec = serde_json::from_str(text).expect("a policy document");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    assert!(
        !alone_under(engine),
        "a canary stands in the one pick's way"
    );
    assert_eq!(first_under(engine), SingleFirst::Decision);
    document.bindings[0].canary = None;
    assert_eq!(first_under(&engine_of(&document)), SingleFirst::Place);

    let list = pool(4);
    for worker in &list[..3] {
        (0..5).for_each(|_| worker.increment_load());
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for _ in 0..8 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(
            place_in(&list, &placement),
            3,
            "the canary's profile decides"
        );
        assert_eq!(placement.profile, "next");
    }
}

/// A plain request's place asked ahead of its maker is the place its
/// decision answers. Two engines of one document start their lists at the
/// same turn. One is asked through the call, which asks the place first,
/// and one is asked a decision. Twenty requests land on the same workers in
/// the same order, a worker that is not ready passed over by both. The
/// placement names the profile's label and no routing value and owes
/// nothing. No whole decision is made, and no lease takes an id.
#[test]
fn a_place_asked_ahead_is_the_place_a_decision_answers() {
    for turn in [0, 7, 22] {
        let roads = [
            by_turn(EventSet::NONE, false),
            by_turn(EventSet::NONE, false),
        ];
        let lists = [pool(5), pool(5)];
        let members = lists.each_ref().map(|list| {
            list[3].set_status(WorkerStatus::NotReady);
            PublishedList::new(Arc::clone(list))
        });
        let mut places = [Vec::new(), Vec::new()];
        for (road, (engine, _)) in roads.iter().enumerate() {
            assert_eq!(first_under(engine), SingleFirst::Place);
            let lent = members[road].lent();
            let word = &engine.members_of(lent).rotation.0;
            word.store(turn, atomic::Ordering::Relaxed);
            let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            // The list's turn lands on the worker that is not ready once
            // in five: the pick's own pass over the workers that are ready
            // places that request on the first of them, by either road.
            for _ in 0..20 {
                let placement = if road == 0 {
                    engine.place(&request)
                } else {
                    single(engine.loaded(), &request, Some(lent), &mut Call::default())
                };
                let placement = placement.expect("a placement");
                assert!(!placement.owes_events() && placement.decode.is_none());
                let named = (placement.profile, placement.routing_key);
                assert_eq!(named, ("random", None));
                places[road].push(place_in(&lists[road], &placement));
            }
            let stepped = word.load(atomic::Ordering::Relaxed);
            assert_eq!(stepped, turn + 20, "a turn a request");
            let ids = engine.leases.0.load(atomic::Ordering::Relaxed);
            assert_eq!(ids, LeaseId::OWN, "no id taken");
        }
        assert_eq!(places[0], places[1], "from turn {turn}");
        let in_turn = |at: usize| match (turn as usize + at) % 5 {
            3 => 0,
            place => place,
        };
        let placed: Vec<usize> = (0..20).map(in_turn).collect();
        assert_eq!(places[0], placed, "from turn {turn}");
        for (_, budgets) in &roads {
            assert_eq!(budgets.lock().len(), 0, "no whole decision");
        }
    }
}

/// A plain request whose pick ahead keeps nobody is asked its first
/// decision behind that pick, and the decision asks no pick again. Over a
/// list no worker of which is ready, under a picker whose every pick alone
/// steps its list's word, the request leaves one step in the word, and is
/// answered the decision's shed. A request asked a decision at once, on a
/// second engine of the document, leaves one step too and is answered the
/// same.
#[test]
fn a_pick_ahead_that_keeps_nobody_is_asked_once() {
    let mut said = Vec::new();
    for ahead in [true, false] {
        let (engine, budgets) = by_turn(EventSet::NONE, false);
        let list = pool(3);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let word = &engine.members_of(lent).rotation.0;
        word.store(20, atomic::Ordering::Relaxed);
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        for asked in 1..=3 {
            let answer = if ahead {
                engine.place(&request)
            } else {
                single(engine.loaded(), &request, Some(lent), &mut Call::default())
            };
            said.push(answer.expect_err("no worker is ready"));
            let stepped = word.load(atomic::Ordering::Relaxed);
            assert_eq!(stepped, 20 + asked, "one pick a request");
            assert_eq!(budgets.lock().len(), 0, "the filters kept nobody");
        }
        assert_eq!(engine.faults(), 0);
    }
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(said, vec![shed; 6]);
}

/// A pick asked ahead of a making runs under the engine's catch, as a
/// decision does. A picker that panics there costs its request alone: the
/// request is answered a fault, the fault is counted, and nothing unwinds
/// into the caller. So it is for a list lent with facts of another count
/// than its workers, which is refused where its value is made: the pick's
/// ask of the list's cell is the list's first.
#[test]
fn a_pick_ahead_that_panics_costs_its_request_alone() {
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    let (engine, budgets) = by_turn(EventSet::NONE, true);
    assert_eq!(first_under(engine), SingleFirst::Place);
    let members = PublishedList::new(pool(3));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for fault in 1..=2 {
        assert_eq!(engine.place(&request).err(), faulted);
        assert_eq!(engine.faults(), fault);
    }
    assert_eq!(budgets.lock().len(), 0, "no decision behind a fault");

    let engine = hosted(preset("round_robin"));
    assert_eq!(first_under(engine), SingleFirst::Place);
    let list = pool(3);
    let short = [FixedFacts::default(); 2];
    let cell = ListCell::default();
    let lent = LentList {
        workers: &list,
        cell: &cell,
        facts: Some(&short),
    };
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    assert_eq!(engine.place(&request).err(), faulted, "the pick's fill");
    assert_eq!(engine.faults(), 1);
}

/// The charge and the pick of a charged place run under the engine's
/// catch, with the list's value that they read, as a whole decision's do:
/// a failure there is answered a fault and counted, and nothing unwinds.
///
/// The charge's own step takes no input that fails, and through the call
/// the pick ahead makes the list's value first. So the road's own
/// function is asked over a list whose value is not made yet, lent with
/// facts of another count than its workers.
#[test]
fn a_fault_at_a_charged_place_costs_its_request_alone() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"turns":{"filter":["healthy","not-overloaded","not-tried"],
          "pick":"round-robin"}},
        "admissions":{"batch":{
          "rate_limits":[{"by":"admission","requests_per_minute":600}]}},
        "bindings":[{"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Place);
    let list = pool(3);
    let (short, cell) = ([FixedFacts::default(); 2], ListCell::default());
    let lent = LentList {
        workers: &list,
        cell: &cell,
        facts: Some(&short),
    };
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    for fault in 1..=2 {
        let answer = charged_ahead(engine.loaded(), &request, lent);
        assert_eq!(answer.err(), faulted, "the list's fill");
        assert_eq!(engine.faults(), fault);
    }
}

/// A budget sheds no first decision, behind a pick too. Over a list no
/// worker of which is ready, a pick two milliseconds long keeps nobody. A
/// request that states a budget of one millisecond is answered its
/// decision's shed all the same, and not the budget's: asked through the
/// call, and asked a decision at once on a second engine of the document.
///
/// The decision behind a pick is given the whole budget, and its call
/// counts the budget from the instant read ahead of the pick. An ask
/// behind a pick whose call began five milliseconds ago states the whole
/// millisecond to its decision, and any later ask of that call is shed
/// under `budget`.
#[test]
fn a_budget_is_counted_from_ahead_of_the_pick() {
    let shed = |reason, emptied_by| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        side: None,
    };
    for ahead in [true, false] {
        let (engine, _) = by_turn_at(EventSet::NONE, false, true);
        assert_eq!(first_under(engine), SingleFirst::Place);
        let list = pool(3);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let request = PlaceRequest {
            budget_micros: 1_000,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        let answer = if ahead {
            engine.place(&request)
        } else {
            single(engine.loaded(), &request, Some(lent), &mut Call::default())
        };
        let unready = shed(ShedReason::NoEndpoints, "healthy");
        assert_eq!(answer.err(), Some(unready), "asked ahead: {ahead}");
    }

    let (engine, _, budgets) = in_order_budgets(false);
    let members = PublishedList::new(pool(3));
    let lent = members.lent();
    let request = PlaceRequest {
        budget_micros: 1_000,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
    };
    let began = Instant::now().checked_sub(Duration::from_millis(5));
    let mut call = Call {
        began: Some(began.expect("a clock five milliseconds old")),
        ..Call::default()
    };
    let placement = ask::<false, true>(engine.loaded(), &request, Some(lent), &mut call);
    drop(placement.expect("a placement"));
    assert_eq!(*budgets.lock(), [1_000], "the whole budget");
    let spent = || shed(ShedReason::Deadline, "budget");
    assert_eq!(call.left(&request), Err(spent()), "what the call has left");
    let later = single(engine.loaded(), &request, Some(lent), &mut call);
    assert_eq!(later.err(), Some(spent()));
    assert_eq!(*budgets.lock(), [1_000], "no decision for a spent budget");
}

/// A plain request that states a route's rule is asked a decision at once
/// under a document that asks a place first too: where its rule is asked is
/// its call's asks' to say. Under each of the three presets one pick
/// decides, the rule takes the last two workers of four: twelve requests
/// land on those two, and the rule is asked for each.
#[test]
fn a_request_that_states_a_rule_is_asked_a_decision() {
    for name in ["round_robin", "random", "passthrough"] {
        let engine = hosted(preset(name));
        assert_eq!(first_under(engine), SingleFirst::Place, "{name}");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let taken = [2, 3].map(|at: usize| worker_id(list[at].as_ref()));
        let calls = Cell::new(0);
        let admits = |worker: &dyn Worker| {
            calls.set(calls.get() + 1);
            taken.contains(&worker_id(worker))
        };
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        for turn in 0..12 {
            let before = calls.get();
            let placement = engine.place(&request).expect("a placement");
            let place = place_in(&list, &placement);
            assert!(place >= 2, "{name}, request {turn}: place {place}");
            assert!(calls.get() > before, "{name}, request {turn}: the rule");
        }
    }
}
