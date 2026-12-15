//! The cases of a single request whose hard demand every worker of its
//! list meets, asked through the call ([`not_plain`]). Under a preset
//! that asks a plain request no decision first, it lands where its
//! decision landed it and where a request that states no demand lands, and
//! no decision is made for it once the list's records stand, whatever the
//! kind of its demand. One that states a key follows the key. A retry is
//! asked its decision, as it was. So is a request whose demand a worker of
//! its list fails, under any picker but the crate's own rotation: that
//! rotation's cases stand apart ([`unmet_demand`]).
//!
//! [`unmet_demand`]: super::unmet_demand

use super::*;
use crate::{
    document::{MANUAL_SESSION_HEADER, PRESETS},
    engine::demands::References,
};

/// The runtime each case's request is held to.
pub(super) const HELD: u32 = 7;

/// The presets that ask a plain single request no decision first and name
/// it no target: its place, its draw, or whether it states a key.
const AHEAD: [&str; 5] = [
    "round_robin",
    "random",
    "passthrough",
    "power_of_two",
    "manual",
];

/// A list of `size` workers as a host publishes it with the facts of
/// each: `facts_at` writes what the worker at a place states.
pub(super) fn stating_facts(
    size: usize,
    facts_at: impl Fn(usize, &mut FixedFacts),
) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    let list = pool(size);
    let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
        let at = list.iter().position(|held| Arc::ptr_eq(held, worker));
        let mut facts = FixedFacts::default();
        facts_at(at.expect("a worker of the list"), &mut facts);
        facts
    });
    (list, members)
}

/// A list of `size` workers as a host publishes it with a fact of each:
/// the worker at a place states the runtime `runtime_at` names for it.
pub(super) fn stating(
    size: usize,
    runtime_at: impl Fn(usize) -> u32,
) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    stating_facts(size, |at, facts| facts.demands.runtime = runtime_at(at))
}

/// A demand a decision judges behind a request's runtime: its name, the
/// demand, what a worker that meets it states, and what one that fails it
/// states.
pub(super) type Kind = (
    &'static str,
    Demands,
    fn(&mut FixedFacts),
    fn(&mut FixedFacts),
);

/// Each kind of demand behind the runtime, in the order a decision judges
/// them. A worker that states nothing fails each but the window's: it
/// takes a request of any size, so the worker that fails that demand
/// states a window narrower than the request's input.
pub(super) fn kinds() -> [Kind; 6] {
    let none = Demands::default();
    let nothing: fn(&mut FixedFacts) = |_| {};
    [
        (
            "vision",
            Demands {
                vision: true,
                ..none
            },
            |facts| facts.vision = true,
            nothing,
        ),
        (
            "references",
            Demands {
                references: References::Any,
                ..none
            },
            |facts| facts.demands.references = true,
            nothing,
        ),
        (
            "cache-partition",
            Demands {
                cache_salt: true,
                extra_key: true,
                ..none
            },
            |facts| {
                facts.demands.support.cache_salt = true;
                facts.demands.support.extra_key = true;
            },
            |facts| facts.demands.support.cache_salt = true,
        ),
        (
            "window",
            Demands {
                input_window: 100,
                output_window: 50,
                ..none
            },
            |facts| facts.demands.window = 4_096,
            |facts| facts.demands.window = 64,
        ),
        (
            "decoding",
            Demands {
                decoding: 3,
                ..none
            },
            |facts| facts.demands.decoding = 3,
            nothing,
        ),
        (
            "realtime",
            Demands {
                realtime: true,
                ..none
            },
            |facts| facts.demands.realtime = true,
            nothing,
        ),
    ]
}

/// A request over `members`: held to [`HELD`], or one that states no
/// demand.
pub(super) fn over(members: &PublishedList, held: bool) -> PlaceRequest<'_> {
    PlaceRequest {
        demands: Demands {
            runtime: if held { HELD } else { 0 },
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

/// A request whose demand every worker of its list meets lands where its
/// decision landed it, and where a request that states no demand lands.
/// Under the two presets whose pick the list alone tells, three engines of
/// one document start a list of five at the same turn, its fourth worker
/// not ready. One is asked twenty held requests through the call. One is
/// asked the decision of each such request, as the call asked it before.
/// One is asked twenty requests that state no demand. The three land on
/// the same workers in the same order.
#[test]
fn a_met_demand_lands_where_its_decision_landed_it() {
    for name in ["round_robin", "passthrough"] {
        for turn in [0, 7] {
            let places = [0, 1, 2].map(|road| {
                let engine = hosted(preset(name));
                assert_eq!(first_under(engine), SingleFirst::Place, "{name}");
                let (list, members) = stating(5, |_| HELD);
                list[3].set_status(WorkerStatus::NotReady);
                let lent = members.lent();
                let word = &engine.members_of(lent).rotation.0;
                word.store(turn, atomic::Ordering::Relaxed);
                let request = over(&members, road != 2);
                let asked = |_| {
                    let placement = if road == 1 {
                        single(engine.loaded(), &request, Some(lent), &mut Call::default())
                    } else {
                        engine.place(&request)
                    };
                    place_in(&list, &placement.expect("a placement"))
                };
                (0..20).map(asked).collect::<Vec<_>>()
            });
            assert_eq!(places[0], places[1], "{name} from turn {turn}: decided");
            assert_eq!(places[0], places[2], "{name} from turn {turn}: no demand");
            assert!(!places[0].contains(&3), "{name}: the worker not ready");
        }
    }
}

/// No decision is made for a request whose demand its whole list meets,
/// once the list's records stand. Under a picker that notes each whole
/// decision and steps the list's word at each pick alone, the first held
/// request of a list nothing was asked of is decided: that decision makes
/// the list's records. Each of the twelve requests behind it is one pick,
/// in the list's turn: twelve steps of the word, and no decision more.
/// Over a second list, whose records stand ahead of its first request, no
/// request is decided.
#[test]
fn a_met_demand_is_asked_no_decision_once_the_records_stand() {
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (list, members) = stating(4, |_| HELD);
    let request = over(&members, true);
    let first = engine.place(&request).expect("a placement");
    assert!(place_in(&list, &first) < 4);
    assert_eq!(budgets.lock().len(), 1, "the first is decided");
    let word = &engine.members_of(members.lent()).rotation.0;
    let start = word.load(atomic::Ordering::Relaxed);
    for asked in 0..12 {
        let placement = engine.place(&request).expect("a placement");
        let turn = (start + asked) % 4;
        assert_eq!(
            place_in(&list, &placement),
            turn as usize,
            "request {asked}"
        );
    }
    assert_eq!(budgets.lock().len(), 1, "no decision more");
    let stepped = word.load(atomic::Ordering::Relaxed) - start;
    assert_eq!(stepped, 12, "a pick a request");

    let (list, members) = stating(4, |_| HELD);
    let request = over(&members, true);
    let word = &engine.members_of(members.lent()).rotation.0;
    word.store(0, atomic::Ordering::Relaxed);
    for asked in 0..12 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(place_in(&list, &placement), asked % 4, "request {asked}");
    }
    assert_eq!(budgets.lock().len(), 1, "the records stood: no decision");
    assert_eq!(word.load(atomic::Ordering::Relaxed), 12, "a pick a request");
    assert_eq!(engine.faults(), 0);
}

/// Under each stock preset a request whose demand every worker of its list
/// meets is placed, as a request that states no demand is, on a worker that
/// is ready. Over a list of four whose second worker is not ready, twelve
/// held requests and twelve that state no demand each land on one of the
/// three others.
#[test]
fn a_met_demand_is_placed_under_each_stock_preset() {
    for name in PRESETS {
        for held in [true, false] {
            let engine = hosted(preset(name));
            let (list, members) = stating(4, |_| HELD);
            list[1].set_status(WorkerStatus::NotReady);
            let request = over(&members, held);
            for asked in 0..12 {
                let placement = engine.place(&request).expect("a placement");
                let place = place_in(&list, &placement);
                assert_ne!(place, 1, "{name}, held {held}, request {asked}");
            }
            assert_eq!(engine.faults(), 0, "{name}, held {held}");
        }
    }
}

/// A request whose demand a worker of its list fails goes to no such
/// worker, under any stock preset. Over a list of four whose first worker
/// states another runtime, held requests under each stock preset land on
/// the three others alone: forty under each preset that asks a plain
/// request no decision first, where a pick that read no demand would take
/// the first worker. Under a host's own picker that takes turns, which
/// notes each whole decision, each of twelve such requests is one, as it
/// was, and none steps the list's word: the pick among the workers that
/// meet a demand is the crate's own rotation's alone.
#[test]
fn a_demand_a_worker_fails_keeps_its_request_from_that_worker() {
    let other = |at: usize| if at == 0 { HELD + 1 } else { HELD };
    for name in PRESETS {
        let engine = hosted(preset(name));
        let (list, members) = stating(4, other);
        let request = over(&members, true);
        let asks = if AHEAD.contains(&name) { 40 } else { 12 };
        for asked in 0..asks {
            let placement = engine.place(&request).expect("a placement");
            assert_ne!(place_in(&list, &placement), 0, "{name}, request {asked}");
        }
        assert_eq!(engine.faults(), 0, "{name}");
    }
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    let (list, members) = stating(4, other);
    let request = over(&members, true);
    let word = &engine.members_of(members.lent()).rotation.0;
    word.store(0, atomic::Ordering::Relaxed);
    for asked in 0..12 {
        let placement = engine.place(&request).expect("a placement");
        assert_ne!(place_in(&list, &placement), 0, "request {asked}");
    }
    assert_eq!(budgets.lock().len(), 12, "a decision a request");
    assert_eq!(word.load(atomic::Ordering::Relaxed), 0, "no pick alone");
}

/// A request that states a route's rule keeps its demand. Under the preset
/// whose single request is asked whether it states a key, the rule takes
/// the second and the fourth worker of a list of four, and the second
/// states another runtime than the request is held to: each of twelve held
/// requests lands on the fourth.
#[test]
fn a_ruled_request_keeps_its_demand() {
    let engine = hosted(preset("manual"));
    assert_eq!(first_under(engine), SingleFirst::Key);
    let (list, members) = stating(4, |at| if at == 1 { HELD + 1 } else { HELD });
    let taken = [list[1].url().to_owned(), list[3].url().to_owned()];
    let admits = |worker: &dyn Worker| taken.iter().any(|url| url == worker.url());
    let request = PlaceRequest {
        admits: Some(&admits),
        ..over(&members, true)
    };
    for asked in 0..12 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(place_in(&list, &placement), 3, "request {asked}");
    }
    assert_eq!(engine.faults(), 0);
}

/// A keyed request whose demand every worker of its list meets follows
/// its key, as a keyed request that states no demand does. Under the
/// preset whose single request is asked whether it states a key, each of
/// six keys is pinned to a worker of its own, busier than the workers no
/// key holds: a request that states the key and a rule that takes that
/// worker alone is placed and sent there. Three requests of the key then
/// land there: one that states no demand, one held through the call, and
/// one held that is asked its decision, as the call asked it before. A
/// request that read no key would land on an idle worker.
#[test]
fn a_keyed_request_whose_demand_is_met_follows_its_key() {
    let engine = hosted(preset("manual"));
    assert_eq!(first_under(engine), SingleFirst::Key);
    let (list, members) = stating(8, |_| HELD);
    let lent = members.lent();
    // The list's records stand ahead of its first request.
    let _ = engine.members_of(lent);
    let keys = ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"];
    for (at, key) in keys.into_iter().enumerate() {
        let pinned = &list[(3 * at + 1) % 8];
        pinned.increment_load();
        let owner = worker_id(pinned.as_ref());
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let keyed = |held| PlaceRequest {
            headers: &headers,
            ..over(&members, held)
        };
        let admits = |worker: &dyn Worker| worker_id(worker) == owner;
        let ruled = PlaceRequest {
            admits: Some(&admits),
            ..keyed(false)
        };
        let mut placement = engine.place(&ruled).expect("a placement");
        placement.sent(Side::Single);
        assert_eq!(placement.id(), owner, "{key}: pinned");
        for held in [false, true] {
            let next = engine.place(&keyed(held)).expect("a placement");
            assert_eq!(next.id(), owner, "{key}, held {held}");
        }
        let held = keyed(true);
        let decided = single(engine.loaded(), &held, Some(lent), &mut Call::default());
        assert_eq!(decided.expect("a placement").id(), owner, "{key}: decided");
    }
    assert_eq!(engine.faults(), 0);
}

/// A retry whose demand every worker of its list meets is asked its
/// decision, as it was, and that decision reads what the retry tried.
/// Under each preset that asks a plain request no decision first, over a
/// list of four whose records stand, forty held requests that name the
/// first worker as tried land on the three others. Under the picker that
/// notes each whole decision, each of twelve such requests is one, and so
/// is each of twelve held requests of a second attempt that name nothing
/// tried: none steps the list's word.
#[test]
fn a_retry_whose_demand_is_met_is_decided_as_it_was() {
    for name in AHEAD {
        let engine = hosted(preset(name));
        let (list, members) = stating(4, |_| HELD);
        let _ = engine.members_of(members.lent());
        let tried = [worker_id(list[0].as_ref())];
        let retry = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..over(&members, true)
        };
        for asked in 0..40 {
            let placement = engine.place(&retry).expect("a placement");
            assert_ne!(place_in(&list, &placement), 0, "{name}, request {asked}");
        }
        assert_eq!(engine.faults(), 0, "{name}");
    }
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    let (list, members) = stating(4, |_| HELD);
    let word = &engine.members_of(members.lent()).rotation.0;
    word.store(0, atomic::Ordering::Relaxed);
    let tried = [worker_id(list[0].as_ref())];
    let named = PlaceRequest {
        tried: &tried,
        ..over(&members, true)
    };
    let second = PlaceRequest {
        attempt: 1,
        ..over(&members, true)
    };
    for asked in 0..12 {
        let placement = engine.place(&named).expect("a placement");
        assert_ne!(place_in(&list, &placement), 0, "request {asked}");
        engine.place(&second).expect("a placement");
    }
    assert_eq!(budgets.lock().len(), 24, "a decision a request");
    assert_eq!(word.load(atomic::Ordering::Relaxed), 0, "no pick alone");
}

/// Each kind of demand behind a request's runtime is asked no decision
/// where every worker of the list meets it. Under the picker that notes
/// each whole decision, a list of four whose records stand is asked eight
/// requests of each kind: each is one pick in the list's turn, and no
/// decision is made.
#[test]
fn each_kind_of_met_demand_is_asked_no_decision() {
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    assert_eq!(first_under(engine), SingleFirst::Place);
    for (name, demands, meets, _) in kinds() {
        let (list, members) = stating_facts(4, |_, facts| meets(facts));
        let word = &engine.members_of(members.lent()).rotation.0;
        word.store(0, atomic::Ordering::Relaxed);
        let request = PlaceRequest {
            demands,
            ..over(&members, false)
        };
        for asked in 0..8 {
            let placement = engine.place(&request).expect("a placement");
            assert_eq!(place_in(&list, &placement), asked % 4, "{name}, {asked}");
        }
        let stepped = word.load(atomic::Ordering::Relaxed);
        assert_eq!(stepped, 8, "{name}: a pick a request");
    }
    assert_eq!(budgets.lock().len(), 0, "no decision");
    assert_eq!(engine.faults(), 0);
}

/// Under a host's own picker, each kind of demand behind a request's
/// runtime is decided, as it was, where a worker of the list fails it.
/// Under the picker that notes each whole decision, the first worker of a
/// list of four fails the demand and the list's records stand: each of
/// eight requests of a kind is one decision that lands on another worker,
/// and none steps the list's word.
#[test]
fn a_demand_a_worker_fails_behind_the_runtime_is_decided() {
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    for (at, (name, demands, meets, fails)) in kinds().into_iter().enumerate() {
        let stated = |place: usize, facts: &mut FixedFacts| {
            if place == 0 {
                fails(facts);
            } else {
                meets(facts);
            }
        };
        let (list, members) = stating_facts(4, stated);
        let word = &engine.members_of(members.lent()).rotation.0;
        word.store(0, atomic::Ordering::Relaxed);
        let request = PlaceRequest {
            demands,
            ..over(&members, false)
        };
        for asked in 0..8 {
            let placement = engine.place(&request).expect("a placement");
            assert_ne!(place_in(&list, &placement), 0, "{name}, {asked}");
        }
        let decided = budgets.lock().len();
        assert_eq!(decided, 8 * (at + 1), "{name}: a decision a request");
        let stepped = word.load(atomic::Ordering::Relaxed);
        assert_eq!(stepped, 0, "{name}: no pick alone");
    }
    assert_eq!(engine.faults(), 0);
}
