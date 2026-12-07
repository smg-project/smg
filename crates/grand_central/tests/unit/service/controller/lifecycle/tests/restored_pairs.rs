//! A pair's lease restored from a gateway's pages (`hello_pages`): what
//! the store holds of each side and what its engine hears, a side at a
//! time. The cases run as the single's do (`restored`): pages read by the
//! session's own reader, restored over a store with every worker listed.

use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::{
    super::{dispatched, released},
    a_completed, a_dispatched, a_released, completed, decided, decode_on, issued_pair,
    lease_on_file::{Bed, Event, DISPATCH_TTL, GATEWAY, GENERATION},
    open,
    restored::{listed, restored, sent, sides, SERVED},
    under_bucket,
};
use crate::{
    engine::view::WorkerId,
    service::proto,
    store::{LeaseState, MemoryStore},
    tracking::lease::{LeaseId, ReleaseReason, Side, REMEMBERED},
};

/// The decode every pair here stands on, at its rank 0.
const DECODE: WorkerId = WorkerId(9);

/// One side of the pair `id` as a gateway that holds it asserts it, keyed
/// and sized as [`sent`] states a single's lease: the prefill on
/// [`SERVED`], the decode on [`DECODE`].
fn side(id: u64, side: proto::Side, dispatched: bool) -> proto::LeaseAssertion {
    let mut said = sent(id);
    said.dispatched = dispatched;
    if side == proto::Side::Decode {
        said.worker_id = DECODE.0;
    }
    said.lease.as_mut().expect("a lease").side = side.into();
    said
}

/// A `Dispatched` frame on `side` of the lease `id`, at its first target.
fn frame(id: u64, side: proto::Side) -> proto::Dispatched {
    proto::Dispatched {
        side: side.into(),
        ..a_dispatched(id)
    }
}

/// What a word says in short: its kind, the side it is of and the worker
/// that side books.
fn word(event: &Event) -> (&'static str, Side, WorkerId) {
    match event {
        Event::Issued(lease, _) => ("issued", lease.side, lease.booked),
        Event::Dispatched(lease, _, side, _) => ("dispatched", *side, lease.booked),
        Event::Completed(lease, _) => ("completed", lease.side, lease.booked),
        Event::Released(lease, _) => ("released", lease.side, lease.booked),
    }
}

/// What the bed's stages were told since the last read, each word in
/// short ([`word`]).
fn words(bed: &Bed) -> Vec<(&'static str, Side, WorkerId)> {
    bed.told().iter().map(word).collect()
}

/// Where the pair `id` stands on file: its prefill, then its decode.
fn stands(store: &MemoryStore, id: u64) -> Option<(LeaseState, LeaseState)> {
    let pair = sides(store, id)?;
    Some((pair.record.state, pair.decode?.state))
}

/// A pair both sides of which the pages list returns a side at a time,
/// the two assertions joined by their id whatever their order on a page.
/// The prefill's dispatch files the pair: its stages hear both sides'
/// issues and then that dispatch, and the decode's follows on the worker
/// its page names. A decode side stated chosen stands chosen behind the
/// restore and is told to nobody. Its own `Dispatched` frame books it, as
/// it books any chosen side.
#[test]
fn a_listed_pair_is_filed_by_its_prefills_dispatch_and_its_decode_follows() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let mut chosen = side(2, proto::Side::Decode, false);
    chosen.chosen = true;
    let pages = listed(vec![
        side(1, proto::Side::Decode, true),
        chosen,
        side(2, proto::Side::Prefill, true),
        side(1, proto::Side::Prefill, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 4, "a side a count");
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
    assert_eq!(stands(&bed.store, 2), Some((sent, LeaseState::Chosen)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Prefill, SERVED),
            ("dispatched", Side::Decode, DECODE),
            ("issued", Side::Prefill, SERVED),
            ("dispatched", Side::Prefill, SERVED),
        ]
    );
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Decode), at).expect("the frame reads");
    assert_eq!(stands(&bed.store, 2), Some((sent, sent)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
}

/// A decode side the pages list alone is of a pair whose prefill ended at
/// its gateway. The pair is filed with that side ended, under a record
/// that names no prefill worker, and the decode's dispatch files it: its
/// stages hear the decode's issue and its dispatch, and no word of a
/// prefill. The decode's end by a frame is told as any side's, and the
/// lease leaves the file with it.
#[test]
fn a_decode_listed_alone_is_filed_under_a_prefill_that_ended() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let pages = listed(vec![side(1, proto::Side::Decode, true)]);
    assert_eq!(restored(&bed.store, &pages, at), 1);
    let pair = sides(&bed.store, 1).expect("on file");
    assert_eq!(
        (pair.record.state, pair.record.target),
        (LeaseState::Completed, WorkerId(0)),
        "an ended side that names no worker"
    );
    let decode = pair.decode.map(|decode| (decode.state, decode.target));
    assert_eq!(decode, Some((LeaseState::Dispatched { at }, DECODE)));
    assert_eq!(MemoryStore::live(&bed.store, GATEWAY), 1);
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(1, DECODE)
    };
    completed(&bed.store, &open(&bed.store, GATEWAY), &ended).expect("the frame reads");
    assert_eq!(sides(&bed.store, 1), None, "its last side's end");
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("completed", Side::Decode, DECODE),
        ]
    );
}

/// A pair the pages list while both its sides wait stands on no file and
/// is told to nobody: its file remembers it. Its prefill's own
/// `Dispatched` frame files it, and its decode's follows. A prefill listed
/// alone is read and not restored, and so is a decode stated dispatched
/// beside a prefill that waits: a frame for either files nothing.
#[test]
fn a_waiting_pair_is_filed_by_its_prefills_own_dispatch() {
    let bed = Bed::new();
    let at = bed.now + Duration::from_secs(40);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, false),
        side(1, proto::Side::Decode, false),
        side(2, proto::Side::Prefill, true),
        side(3, proto::Side::Prefill, false),
        side(3, proto::Side::Decode, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 2, "the pair that waits");
    assert_eq!([1, 2, 3].map(|id| sides(&bed.store, id)), [None; 3]);
    assert_eq!(bed.told(), []);
    let hand = open(&bed.store, GATEWAY);
    for side in [proto::Side::Prefill, proto::Side::Decode] {
        dispatched(&bed.store, &hand, &frame(1, side), at).expect("the frame reads");
    }
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((sent, sent)));
    for id in [2, 3] {
        dispatched(&bed.store, &hand, &frame(id, proto::Side::Prefill), at)
            .expect("the frame reads");
        assert_eq!(sides(&bed.store, id), None, "not restored");
    }
}

/// Where a page lists a side of a pair, its gateway's build lists pairs:
/// each dispatched side of its pairs on file that no page lists is
/// released as expired, the side alone, and its engine is told. A listed
/// pair on file stays as held and is counted, and a side that waits is
/// left to its deadline. The word `chosen` is not read of a prefill: one
/// that states it is listed all the same, and stays.
#[test]
fn a_dispatched_side_no_page_lists_is_released_where_the_pages_list_a_pair() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    for id in [1, 2] {
        let places = (SERVED, DECODE);
        issued_pair(
            &bed.store,
            (id, GENERATION),
            places,
            LeaseState::ISSUED,
            bed.now,
        );
        dispatched(&bed.store, &hand, &frame(id, proto::Side::Prefill), bed.now)
            .expect("the frame reads");
    }
    let held = (LeaseState::Dispatched { at: bed.now }, LeaseState::ISSUED);
    assert_eq!([1, 2].map(|id| stands(&bed.store, id)), [Some(held); 2]);
    let _ = bed.told();

    // The pages list the second pair as its file holds it, and nothing of
    // the first. Its prefill states a word that is a decode side's.
    let at = bed.now + Duration::from_secs(1);
    let mut prefill = side(2, proto::Side::Prefill, true);
    prefill.chosen = true;
    let pages = listed(vec![prefill, side(2, proto::Side::Decode, false)]);
    assert_eq!(restored(&bed.store, &pages, at), 2, "on file, as held");
    assert_eq!(stands(&bed.store, 2), Some(held));
    let expired = LeaseState::Released(ReleaseReason::Expired);
    assert_eq!(stands(&bed.store, 1), Some((expired, LeaseState::ISSUED)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

/// A `Hello` that says it and its pages state all its gateway holds lets
/// the pages' silence on pairs read as none: a build that says the word
/// lists each pair it holds. The pages here list a pin alone. Behind a
/// `Hello` without the word the pair on file stays whole, as behind the
/// pages of an older build, which lists no pair it holds. Behind one that
/// says the word the pair's dispatched side is released as expired, the
/// side alone, and its engine is told. The side that waits is left to its
/// deadline.
#[test]
fn a_dispatched_side_no_page_lists_is_released_where_the_hello_states_all() {
    use super::restored::restored_behind;
    use crate::service::controller::hello_pages::tests::{counted, pin, pin_page};

    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let places = (SERVED, DECODE);
    issued_pair(
        &bed.store,
        (1, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    dispatched(&bed.store, &hand, &frame(1, proto::Side::Prefill), bed.now)
        .expect("the frame reads");
    let held = (LeaseState::Dispatched { at: bed.now }, LeaseState::ISSUED);
    assert_eq!(stands(&bed.store, 1), Some(held));
    let _ = bed.told();

    // The gateway holds a pin and no lease, and its pages list that pin.
    let at = bed.now + Duration::from_secs(1);
    let mut pages = counted(0, 1);
    let pins = pin_page(vec![pin(41, SERVED.0, 30)], true);
    pages.page(&pins).expect("the page reads");
    assert_eq!(restored_behind(&bed.store, &pages, false, at), 0);
    assert_eq!(stands(&bed.store, 1), Some(held), "no word: it stays");
    assert!(words(&bed).is_empty(), "and nobody is told of it");

    assert_eq!(restored_behind(&bed.store, &pages, true, at), 0);
    let expired = LeaseState::Released(ReleaseReason::Expired);
    assert_eq!(stands(&bed.store, 1), Some((expired, LeaseState::ISSUED)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

/// A pair on file is handed each dispatch its page states that still moves
/// a side of it. A prefill that waits is dispatched, and its lease takes a
/// whole new dispatch deadline at the restore. A decode that stands chosen
/// is booked by its dispatch, and its lease's deadline stands as it stood:
/// no side of it waits. A decode listed alone is dispatched beside a
/// prefill that waits on file. That prefill is left to its deadline, the
/// new one: the pass behind the first ends nothing, and the pass behind
/// the new one ends that side.
#[test]
fn a_pair_on_file_is_handed_each_dispatch_its_page_states_that_still_moves_a_side() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let waits = LeaseState::ISSUED;
    for (id, stands) in [(1, waits), (2, LeaseState::Chosen), (3, waits)] {
        let places = (SERVED, DECODE);
        issued_pair(&bed.store, (id, GENERATION), places, stands, bed.now);
    }
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Prefill), bed.now)
        .expect("the frame reads");
    let _ = bed.told();
    let deadline = |id: u64| sides(&bed.store, id).map(|pair| pair.record.dispatch_deadline);
    let first = bed.now + DISPATCH_TTL;
    assert_eq!([1, 2, 3].map(deadline), [Some(first); 3]);

    let at = bed.now + Duration::from_secs(3);
    let pages = listed(vec![
        side(1, proto::Side::Prefill, true),
        side(1, proto::Side::Decode, false),
        side(2, proto::Side::Prefill, true),
        side(2, proto::Side::Decode, true),
        side(3, proto::Side::Decode, true),
    ]);
    assert_eq!(restored(&bed.store, &pages, at), 5);
    let sent = LeaseState::Dispatched { at };
    let held = LeaseState::Dispatched { at: bed.now };
    assert_eq!(stands(&bed.store, 1), Some((sent, waits)));
    assert_eq!(stands(&bed.store, 2), Some((held, sent)));
    assert_eq!(stands(&bed.store, 3), Some((waits, sent)));
    assert_eq!(
        words(&bed),
        [
            ("dispatched", Side::Prefill, SERVED),
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
    let new = at + DISPATCH_TTL;
    assert_eq!(
        [1, 2, 3].map(deadline),
        [Some(new), Some(first), Some(new)],
        "a lease a side of which waited takes a new deadline"
    );
    let behind = Duration::from_secs(1);
    assert!(MemoryStore::expire(&bed.store, first + behind).is_empty());
    assert_eq!(MemoryStore::expire(&bed.store, new + behind).len(), 1);
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&bed.store, 3), Some((abandoned, sent)));
    assert_eq!(words(&bed), [("released", Side::Prefill, SERVED)]);
}

/// A side the dispatch deadline ended while its pair's other side was in
/// flight stands released on file, and its file remembers the lease. A
/// page that says the side was dispatched takes it up again, as its own
/// late `Dispatched` frame would: the side stands dispatched at the
/// restore, and its stages hear its issue again and then its dispatch.
/// Both shapes: a decode a call issued while its prefill was in flight,
/// and a prefill whose decode was sent first.
#[test]
fn a_side_the_deadline_ended_beside_one_in_flight_is_taken_up_by_its_pages_dispatch() {
    let bed = Bed::new();
    let hand = open(&bed.store, GATEWAY);
    let places = (SERVED, DECODE);
    // The first pair's decode stands chosen until a call issues it, behind
    // its prefill's dispatch. The second pair's decode is sent first.
    issued_pair(
        &bed.store,
        (1, GENERATION),
        places,
        LeaseState::Chosen,
        bed.now,
    );
    issued_pair(
        &bed.store,
        (2, GENERATION),
        places,
        LeaseState::ISSUED,
        bed.now,
    );
    for (id, side) in [(1, proto::Side::Prefill), (2, proto::Side::Decode)] {
        dispatched(&bed.store, &hand, &frame(id, side), bed.now).expect("the frame reads");
    }
    let called = decode_on(DECODE, LeaseState::ISSUED);
    MemoryStore::issue_decode(&bed.store, GATEWAY, LeaseId(1), called, bed.now)
        .expect("the side stands chosen");
    bed.deadline_passes();
    let held = LeaseState::Dispatched { at: bed.now };
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&bed.store, 1), Some((held, abandoned)));
    assert_eq!(stands(&bed.store, 2), Some((abandoned, held)));
    let _ = bed.told();

    let at = bed.now + Duration::from_secs(40);
    let both =
        |id: u64| [proto::Side::Prefill, proto::Side::Decode].map(|part| side(id, part, true));
    let pages = listed([both(1), both(2)].concat());
    assert_eq!(restored(&bed.store, &pages, at), 4);
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&bed.store, 1), Some((held, sent)));
    assert_eq!(stands(&bed.store, 2), Some((sent, held)));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
            ("issued", Side::Prefill, SERVED),
            ("dispatched", Side::Prefill, SERVED),
        ]
    );
}

/// A thread at work at a file applies what a hand left there at its next
/// take. Until then the dispatch that takes a side up again waits, and the
/// restore goes on: as many waiting leases as the file remembers are laid
/// behind it. What the file remembers of the pair is held outside that
/// bound, so the side is taken up once the thread takes: the count the
/// restore answered is true.
#[test]
fn a_side_taken_up_outlasts_every_lay_behind_it_while_another_thread_works() {
    let store = Arc::new(MemoryStore::new());
    let (t0, hand) = (Instant::now(), open(&store, GATEWAY));
    // The pair's decode is sent first, and the deadline's pass ends its
    // prefill beside it.
    let places = (SERVED, DECODE);
    issued_pair(&store, (1, GENERATION), places, LeaseState::ISSUED, t0);
    dispatched(&store, &hand, &frame(1, proto::Side::Decode), t0).expect("the frame reads");
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(MemoryStore::expire(&store, end).len(), 1);
    let held = LeaseState::Dispatched { at: t0 };
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(stands(&store, 1), Some((abandoned, held)));

    let at = t0 + Duration::from_secs(40);
    let waiting = u64::try_from(REMEMBERED).expect("a count");
    let mut leases = [proto::Side::Prefill, proto::Side::Decode]
        .map(|part| side(1, part, true))
        .to_vec();
    leases.extend((2..=waiting + 1).map(|id| {
        let mut waits = sent(id);
        waits.dispatched = false;
        waits
    }));
    let pages = listed(leases);
    let (worked, works) = mpsc::channel();
    let (take, takes) = mpsc::channel::<()>();
    let worker = Arc::clone(&store);
    thread::scope(|scope| {
        scope.spawn(move || {
            let place = worker.at_work();
            worked.send(()).expect("the case waits");
            // The case restored and let its end go: the thread's next take.
            let _ = takes.recv();
            place.apply();
        });
        works.recv().expect("the thread is at work");
        let stand = restored(&store, &pages, at);
        assert_eq!(u64::from(stand), waiting + 2);
        assert_eq!(
            stands(&store, 1),
            Some((abandoned, held)),
            "its dispatch waits for the take"
        );
        drop(take);
    });
    let sent = LeaseState::Dispatched { at };
    assert_eq!(stands(&store, 1), Some((sent, held)));
}

/// A pair its file remembers behind its dispatch deadline, both sides
/// waiting, whose gateway sent the prefill and heard that side's end while
/// no word of it reached the controller: the pages list its decode alone.
/// The remembered prefill takes that end, so the decode's dispatch files
/// the pair, on the worker its file remembers for the ended side. Its
/// stages hear the decode's issue again and its dispatch, and no word of
/// the prefill. A decode listed alone while it waits is filed so by its
/// own `Dispatched` frame. A pair its file remembers with the decode ended
/// is not restored by a page that lists that decode: no dispatch moves
/// it, and it is not counted.
#[test]
fn a_remembered_pair_whose_prefill_waits_is_filed_by_its_decode_listed_alone() {
    let bed = Bed::new();
    for id in [1, 2, 3] {
        let places = (SERVED, DECODE);
        issued_pair(
            &bed.store,
            (id, GENERATION),
            places,
            LeaseState::ISSUED,
            bed.now,
        );
    }
    // The third pair's decode is given up ahead of the deadline.
    let given_up = proto::Released {
        side: proto::Side::Decode.into(),
        ..a_released(3)
    };
    released(&bed.store, &open(&bed.store, GATEWAY), &given_up).expect("the frame reads");
    // The pass takes the pairs off the file whole, and the file remembers
    // them.
    let end = bed.deadline_passes();
    assert_eq!([1, 2, 3].map(|id| sides(&bed.store, id)), [None; 3]);
    let _ = bed.told();

    let at = end + Duration::from_secs(40);
    let pages = listed(vec![
        side(1, proto::Side::Decode, true),
        side(2, proto::Side::Decode, false),
        side(3, proto::Side::Decode, true),
    ]);
    assert_eq!(
        restored(&bed.store, &pages, at),
        2,
        "the third's decode had ended"
    );
    let sent = LeaseState::Dispatched { at };
    let pair = sides(&bed.store, 1).expect("the decode's dispatch files it");
    assert_eq!(
        (pair.record.state, pair.record.target),
        (LeaseState::Completed, SERVED),
        "the remembered prefill, ended"
    );
    assert_eq!(pair.decode.map(|decode| decode.state), Some(sent));
    assert_eq!(
        words(&bed),
        [
            ("issued", Side::Decode, DECODE),
            ("dispatched", Side::Decode, DECODE),
        ]
    );
    // The second waits for its own frame, and nothing is filed of the
    // third.
    assert_eq!([2, 3].map(|id| sides(&bed.store, id)), [None; 2]);
    let hand = open(&bed.store, GATEWAY);
    dispatched(&bed.store, &hand, &frame(2, proto::Side::Decode), at).expect("the frame reads");
    assert_eq!(stands(&bed.store, 2), Some((LeaseState::Completed, sent)));
}

/// What a stage that books at the issue keeps of a decode restored with
/// its prefill ended: the bucket stage books the decode's tokens on the
/// decode's own worker, at the restore. The size's owner leads while it
/// carries nothing, and with the decode's tokens booked on it the balance
/// rule hands the next request of that size to the other worker. The
/// record of the ended prefill names no worker, and nothing is booked for
/// it.
#[test]
fn a_decode_restored_alone_is_booked_on_its_own_worker_at_the_issue() {
    const SIZE: u32 = 3_000;
    let store = under_bucket();
    let at = Instant::now() + Duration::from_secs(40);
    let now_micros = store.micros(at);
    let leads = |seed: u64| {
        let decision = decided(&store, SIZE, seed, now_micros);
        decision.pick().expect("a pick").targets.as_slice()[0].id
    };
    let owner = leads(1);
    assert_eq!(leads(2), owner, "nothing is booked yet");
    let mut said = side(1, proto::Side::Decode, true);
    said.worker_id = owner.0;
    said.lease.as_mut().expect("a lease").tokens = SIZE;
    assert_eq!(restored(&store, &listed(vec![said]), at), 1);
    assert_ne!(leads(3), owner, "the owner carries the decode's tokens");
}
