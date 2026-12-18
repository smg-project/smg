//! A plain single request picked before it is made must agree with a decision
//! without repeating the pick on a miss. See [`by_request`] for request matching
//! and [`retried`] for picks during a retry's first ask.
//! For random draws compare sets. The pick uses the thread's stream and a whole
//! decision uses its own seed, so the order need not match.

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

/// The pool word counts standalone picks, including misses. Only whole decisions
/// record budgets and return filtered targets in list order. `panics` and the
/// 2 ms delay from `slow` affect only `pick_alone`.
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

/// The random preset with [`ByTurn`] and its whole-decision budgets in microseconds.
fn by_turn(hears: EventSet, panics: bool) -> (&'static InProcess, Budgets) {
    by_turn_at(hears, panics, false)
}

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

fn first_under(engine: &InProcess) -> SingleFirst {
    engine.in_force().single_first
}

fn alone_under(engine: &InProcess) -> bool {
    matches!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::Alone(_)
    )
}

fn place_in(list: &[Arc<dyn Worker>], placement: &Placement<'_>) -> usize {
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    list.iter().position(taken).expect("a worker of the list")
}

/// Sampling or lease events can require a decision even for a single pick. In these
/// cases the key comes first when only the session table needs lease events.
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
    let keyed = preset("manual");
    assert!(!alone_under(&keyed), "manual");
    assert_eq!(first_under(&keyed), SingleFirst::Key, "manual");
    let drawn = preset("power_of_two");
    assert!(!alone_under(&drawn), "power_of_two");
    assert_eq!(first_under(&drawn), SingleFirst::Drawn, "power_of_two");
    // The bucket scorer books against the pick's lease.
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
    assert!(alone_under(&ruled), "one pick decides the place");
    assert_eq!(first_under(&ruled), SingleFirst::Key, "the table's word");
    let (silent, _) = by_turn(EventSet::NONE, false);
    assert!(alone_under(silent), "one pick decides the place");
    assert_eq!(first_under(silent), SingleFirst::Place);
}

/// A canary depends on request facts even when it takes 100% of requests.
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
            // On an unready turn, the picker's pass takes the first ready worker on both paths.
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

/// With no ready worker, the first decision must shed without repeating the pick.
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

/// The engine must catch both picker panics and faults on the first fill of the list cell.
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
        summary: None,
    };
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    assert_eq!(engine.place(&request).err(), faulted, "the pick's fill");
    assert_eq!(engine.faults(), 1);
}

/// The charge itself has no failing input. Call `charged_ahead` directly to test its
/// catch during list initialization. Normally the earlier pick fills the cell first.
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
        summary: None,
    };
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    for fault in 1..=2 {
        let answer = charged_ahead(engine.loaded(), &request, lent);
        assert_eq!(answer.err(), faulted, "the list's fill");
        assert_eq!(engine.faults(), fault);
    }
}

/// Even if the pick uses up the budget, the first decision still gets it in full.
/// Later asks count elapsed time from before the pick.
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

/// Even with `SingleFirst::Place`, a ruled first attempt goes straight to the decision path.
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
