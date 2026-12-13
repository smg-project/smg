//! The cases of a keyed request on a lent ring under the engine's own call:
//! its first ask is named the ring's first worker alone, and the worker
//! the call ends on is the one the ring's walk of four ends on.

use std::cell::Cell;

use super::*;
use crate::engine::records::RECORDS_WRITTEN;

/// The keys of the cases.
const KEYS: [&str; 6] = ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"];

/// The order the cases' ring names the list's sixteen workers in.
const ORDER: [usize; 16] = [6, 1, 12, 4, 0, 15, 7, 2, 9, 5, 14, 3, 11, 8, 13, 10];

/// Sixteen ready workers and their caller's ring of them, in [`ORDER`].
fn ringed() -> (Arc<[Arc<dyn Worker>]>, Lent) {
    let list = pool(16);
    let named = ORDER.iter().map(|&at| list[at].url().to_owned());
    let ring = Lent(named.collect());
    (list, ring)
}

/// The places of the first `count` workers the ring reaches from where
/// `key` stands, in the ring's order.
fn reached_by(ring: &Lent, key: &str, count: usize) -> Vec<u32> {
    let from = (ring.position(key) % 16) as usize;
    let around = ORDER.iter().cycle().skip(from).take(count);
    around.map(|&at| at as u32).collect()
}

/// The places of the four workers the ring reaches from where `key`
/// stands, in the ring's order.
fn reached(ring: &Lent, key: &str) -> Vec<u32> {
    reached_by(ring, key, 4)
}

/// The places the decision of one ask of `request` names under `engine`,
/// best first: the ask of a call that spent `spent` asks ahead of it and
/// missed no worker.
fn named(engine: &'static InProcess, request: &PlaceRequest<'_>, spent: usize) -> Vec<u32> {
    let call = Call {
        spent: Cell::new(spent),
        ..Call::default()
    };
    named_by(engine, request, &call)
}

/// The places the decision of `call`'s next ask of `request` names under
/// `engine`, best first.
fn named_by(engine: &'static InProcess, request: &PlaceRequest<'_>, call: &Call) -> Vec<u32> {
    let made = Made::asked(engine.loaded(), request, call);
    let mut whole = None;
    let decided = decide(engine.loaded(), &made, made.plain(), &mut whole);
    assert!(matches!(decided, Ok((None, _))), "a whole decision");
    let (outcome, _) = whole.expect("the decision");
    let pick = outcome.decision.pick().expect("a pick");
    let targets = pick.targets.iter();
    targets.map(|target| target.position).collect()
}

/// A keyed request's first ask under the engine's own call is named the
/// first worker its caller's ring reaches from the key, alone: the call
/// sends to it or decides again, and reads no target behind it. An ask
/// behind a miss is named the four the ring reaches. So is the first ask
/// of a request that states a rule of its route, which may refuse the
/// first of every decision, and every ask under a document that names a
/// shadow. The request is placed on the ring's first worker.
#[test]
fn a_keyed_requests_first_ask_is_named_its_rings_first_worker_alone() {
    let engine = hosted(preset("consistent_hashing"));
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    let twin = document.profiles.values().next().cloned();
    document
        .profiles
        .insert("twin".into(), twin.expect("the preset's profile"));
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    document.generation = 1;
    let shadowed = hosted(engine_of(&document));
    let (list, ring) = ringed();
    let members = PublishedList::new(Arc::clone(&list));
    let every = |_: &dyn Worker| true;
    for key in KEYS {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let four = reached(&ring, key);
        assert_eq!(
            named(engine, &request, 0),
            four[..1],
            "{key}: the first ask"
        );
        assert_eq!(named(engine, &request, 1), four, "{key}: behind a miss");
        let ruled = PlaceRequest {
            admits: Some(&every),
            made: Default::default(),
            ..request
        };
        assert_eq!(named(engine, &ruled, 0), four, "{key}: under a rule");
        assert_eq!(named(shadowed, &request, 0), four, "{key}: a shadow");
        let placed = engine.place(&request).expect("a placement");
        let first = &list[four[0] as usize];
        assert!(Arc::ptr_eq(&placed.worker, first), "{key}: placed");
    }
}

/// Behind a first worker the call cannot send to, a keyed request ends on
/// the worker the ring's walk of four ends on. A worker whose circuit is
/// open when the call comes to it is passed, and the request goes to the
/// next worker the ring reaches. A worker its route's rule refuses is
/// passed the same way. A worker that is not ready when the decision reads
/// it is never named.
#[test]
fn a_keyed_request_ends_where_the_rings_walk_ends_behind_a_first_worker_it_cannot_send_to() {
    let engine = hosted(preset("consistent_hashing"));
    for key in KEYS {
        let (list, ring) = ringed();
        let members = PublishedList::new(Arc::clone(&list));
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let four = reached(&ring, key);
        let at = |rank: usize| &list[four[rank] as usize];
        let placed = |request: &PlaceRequest<'_>| {
            Arc::clone(&engine.place(request).expect("a placement").worker)
        };

        let owner = worker_id(at(0).as_ref());
        let refuses = |worker: &dyn Worker| worker_id(worker) != owner;
        let ruled = PlaceRequest {
            admits: Some(&refuses),
            made: Default::default(),
            ..request
        };
        assert!(Arc::ptr_eq(&placed(&ruled), at(1)), "{key}: the rule");

        trip(at(0));
        assert!(Arc::ptr_eq(&placed(&request), at(1)), "{key}: its circuit");

        at(1).set_status(WorkerStatus::NotReady);
        assert!(Arc::ptr_eq(&placed(&request), at(2)), "{key}: not ready");
    }
}

/// The ring's preset without its `healthy` filter: a worker that is not
/// ready stays a row the ring's walk hands out.
fn unfiltered() -> &'static InProcess {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    hosted(engine_of(&document))
}

/// How many rows of the list `ask` reads.
fn rows_read(ask: impl FnOnce()) -> u32 {
    RECORDS_WRITTEN.with(|written| written.set(0));
    ask();
    RECORDS_WRITTEN.with(Cell::get)
}

/// What a first worker the call cannot send to costs, under a document
/// with no health filter and a ring whose first worker for the key is not
/// ready. The first ask is named that worker alone and reads its one row.
/// The call cannot send to it, gives the decision up and asks again: the
/// second ask is told the worker and is named the four behind it, by five
/// rows. Two decisions and six rows. A request that states a rule of its
/// route is decided as before: one decision names the four from the first
/// worker by four rows. Both end on the worker behind the first.
///
/// Under a document that keeps its health filter the decision reads a
/// worker's state and names no worker that is not ready: the second
/// decision is then paid where a worker's state turns between that read
/// and the call's own.
#[test]
fn a_first_worker_the_call_cannot_send_to_costs_one_decision_more() {
    let engine = unfiltered();
    let every = |_: &dyn Worker| true;
    for key in KEYS {
        let (list, ring) = ringed();
        let members = PublishedList::new(Arc::clone(&list));
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let five = reached_by(&ring, key, 5);
        let at = |rank: usize| &list[five[rank] as usize];
        at(0).set_status(WorkerStatus::NotReady);

        let first = rows_read(|| assert_eq!(named(engine, &request, 0), five[..1], "{key}"));
        let behind = Call {
            spent: Cell::new(1),
            missed: vec![worker_id(at(0).as_ref())],
            ..Call::default()
        };
        let second = rows_read(|| {
            assert_eq!(named_by(engine, &request, &behind), five[1..], "{key}");
        });
        assert_eq!((first, second), (1, 5), "{key}: the rows of each ask");
        let whole = rows_read(|| {
            let placed = engine.place(&request).expect("a placement");
            assert!(Arc::ptr_eq(&placed.worker, at(1)), "{key}: placed");
        });
        assert_eq!(whole, first + second, "{key}: two decisions");

        let ruled = PlaceRequest {
            admits: Some(&every),
            ..request
        };
        let four = rows_read(|| assert_eq!(named(engine, &ruled, 0), five[..4], "{key}"));
        let whole = rows_read(|| {
            let placed = engine.place(&ruled).expect("a placement");
            assert!(
                Arc::ptr_eq(&placed.worker, at(1)),
                "{key}: placed by its rule"
            );
        });
        assert_eq!((four, whole), (4, 4), "{key}: one decision under a rule");
    }
}

/// The rank on its ring, from the key, of the worker a keyed request is
/// placed on where the ring's first `down` workers from the key are not
/// ready, and `None` where the call ends with no worker for the request.
/// Under a document with no health filter each decision names such
/// workers, and the call cannot send to them. `ruled` is a request that
/// states a rule of its route, one that takes every worker.
fn rank_placed(engine: &'static InProcess, key: &str, down: usize, ruled: bool) -> Option<usize> {
    let (list, ring) = ringed();
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [(MANUAL_SESSION_HEADER, key)];
    let every = |_: &dyn Worker| true;
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        admits: if ruled { Some(&every) } else { None },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let around = reached_by(&ring, key, 16);
    for &place in &around[..down] {
        list[place as usize].set_status(WorkerStatus::NotReady);
    }
    match engine.place(&request) {
        Ok(placed) => {
            let found = |&place: &u32| Arc::ptr_eq(&placed.worker, &list[place as usize]);
            Some(around.iter().position(found).expect("a worker of the list"))
        }
        Err(unplaced) => {
            assert!(
                matches!(unplaced, Unplaced::NoWorkers),
                "{key} behind {down}: no worker for the request"
            );
            None
        }
    }
}

/// A first ask that is named one worker alone spends none of the call's
/// three asks. Behind nine workers the call cannot send to, a keyed
/// request is placed on the tenth, where three asks of four place it:
/// the one worker of the first ask, and four of each ask behind it. A
/// request is placed on the first worker the call can send to, wherever
/// that worker stands among the first ten.
#[test]
fn a_keyed_request_behind_nine_workers_it_cannot_send_to_is_placed_on_the_tenth() {
    let engine = unfiltered();
    for key in KEYS {
        for down in 0..=9 {
            let placed = rank_placed(engine, key, down, false);
            assert_eq!(placed, Some(down), "{key} behind {down}");
        }
    }
}

/// The reach of a keyed request's call: the one worker its first ask
/// names and three asks of four behind it, thirteen workers. Behind twelve
/// the call cannot send to the request is placed on the thirteenth, and
/// behind thirteen it is not placed: the fourteenth is not reached. A
/// request that states a rule of its route is named four by each of its
/// three asks, as before: it is placed on the twelfth and not on the
/// thirteenth.
#[test]
fn a_keyed_requests_call_reaches_thirteen_workers_and_no_more() {
    let engine = unfiltered();
    for key in KEYS {
        for down in 10..=12 {
            let placed = rank_placed(engine, key, down, false);
            assert_eq!(placed, Some(down), "{key} behind {down}");
        }
        for down in 13..=15 {
            let placed = rank_placed(engine, key, down, false);
            assert_eq!(placed, None, "{key} behind {down}");
        }
        assert_eq!(rank_placed(engine, key, 11, true), Some(11), "{key}");
        assert_eq!(rank_placed(engine, key, 12, true), None, "{key}");
    }
}

/// The asks of a call none of whose decisions takes a target: three, and
/// one more behind a first ask that was named one target alone and missed
/// one worker. The word is taken back where that ask missed four: the walk
/// so named left its request to the whole decision, which named four, and
/// the ask is one of the three. An ask that was not so named is one of the
/// three whatever it missed.
#[test]
fn a_first_ask_named_one_target_alone_is_none_of_the_calls_three() {
    fn miss<'a>(call: &mut Call, asks: &Cell<usize>) -> Result<Placement<'a>, Unplaced> {
        asks.set(asks.get() + 1);
        call.again(|call| miss(call, asks))
    }
    // The asks of a call whose first ask missed `missed` workers.
    let asks = |alone: bool, missed: u64| {
        let mut call = Call::default();
        call.alone.set(alone);
        call.missed.extend((1..=missed).map(WorkerId));
        let asks = Cell::new(0);
        let ended = miss(&mut call, &asks);
        assert!(matches!(ended, Err(Unplaced::NoWorkers)), "no worker");
        asks.get()
    };
    assert_eq!(asks(false, 4), 3, "three asks of four");
    assert_eq!(asks(false, 1), 3, "not named alone, one worker missed");
    assert_eq!(asks(true, 1), 4, "one worker, and three asks behind it");
    assert_eq!(asks(true, 4), 3, "the whole decision named four");
}
