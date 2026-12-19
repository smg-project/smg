//! For an otherwise plain first attempt under an `AHEAD` preset, list records
//! showing that every worker meets the demand let placement proceed as without it.
//! A key still governs placement. If a worker fails the demand, only the built-in
//! rotation can pick directly among those that meet it (see [`super::unmet_demand`]).

use super::*;
use crate::{
    document::{MANUAL_SESSION_HEADER, PRESETS},
    engine::demands::References,
};

/// The runtime required by `over` when `held` is true.
pub(super) const HELD: u32 = 7;

/// Presets that ask for a place, draw or key first on a plain single request.
const AHEAD: [&str; 5] = [
    "round_robin",
    "random",
    "passthrough",
    "power_of_two",
    "manual",
];

pub(super) fn stating_facts(
    size: usize,
    facts_at: impl Fn(usize, &mut FixedFacts),
) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    let list = pool(size);
    let facts = (0..list.len())
        .map(|at| {
            let mut facts = FixedFacts::default();
            facts_at(at, &mut facts);
            facts
        })
        .collect();
    let members = PublishedList::stating_with_summary(
        Arc::clone(&list),
        facts,
        smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
    );
    (list, members)
}

pub(super) fn stating(
    size: usize,
    runtime_at: impl Fn(usize) -> u32,
) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    stating_facts(size, |at, facts| facts.demands.runtime = runtime_at(at))
}

/// The two callbacks set facts that satisfy and fail the named demand, respectively.
pub(super) type Kind = (
    &'static str,
    Demands,
    fn(&mut FixedFacts),
    fn(&mut FixedFacts),
);

/// Decision order after runtime. Empty facts fail all these demands except the window.
/// An unstated window accepts any size, so the failing case sets one smaller than the input.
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

pub(super) fn over(members: &PublishedList, held: bool) -> PlaceRequest<'_> {
    PlaceRequest {
        demands: Demands {
            runtime: if held { HELD } else { 0 },
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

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

/// On an untouched list the first decision builds the records. Preloading them
/// lets even the first held request use one pick here.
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

/// Make each pinned worker busy so a request that ignores its key would pick an idle one.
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

/// Even with records showing a match, either a tried ID or a nonzero attempt
/// requires a whole decision under the host's `ByTurn` picker.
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

/// Without any demand, either a tried ID or a nonzero attempt alone still
/// bypasses `place_ahead`'s plain single pick and takes a whole decision.
#[test]
fn a_tried_worker_or_nonzero_attempt_alone_is_decided_without_demand() {
    let (engine, budgets) = by_turn(EventSet::NONE, false);
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (list, members) = stating(4, |_| HELD);
    let word = &engine.members_of(members.lent()).rotation.0;
    word.store(0, atomic::Ordering::Relaxed);
    let tried = [worker_id(list[0].as_ref())];
    let named = PlaceRequest {
        tried: &tried,
        ..over(&members, false)
    };
    let second = PlaceRequest {
        attempt: 1,
        ..over(&members, false)
    };
    for asked in 0..12 {
        let placement = engine.place(&named).expect("a placement");
        assert_ne!(place_in(&list, &placement), 0, "request {asked}");
        engine.place(&second).expect("a placement");
    }
    assert_eq!(budgets.lock().len(), 24, "a decision a request");
    assert_eq!(word.load(atomic::Ordering::Relaxed), 0, "no pick alone");
}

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
